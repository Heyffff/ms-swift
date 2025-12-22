# Copyright (c) Alibaba, Inc. and its affiliates.
import asyncio
import hashlib
import inspect
import os
import pickle
import time
from copy import deepcopy
from queue import Queue
from threading import Thread
from typing import Any, AsyncIterator, Dict, Iterator, List, Literal, Optional, Union

import json
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import GenerationConfig, LogitsProcessorList
from transformers.utils import is_torch_npu_available

from swift.llm import InferRequest, Template, TemplateMeta, get_model_tokenizer, safe_snapshot_download, to_device
from swift.plugin import Metric
from swift.tuners import Swift
from ..protocol import (ChatCompletionResponse, ChatCompletionResponseChoice, ChatCompletionResponseStreamChoice,
                        ChatCompletionStreamResponse, ChatMessage, DeltaMessage, EmbeddingResponse,
                        EmbeddingResponseData, RequestConfig, random_uuid)
from .infer_engine import InferEngine
from .utils import AdapterRequest, InferStreamer, LogitsStreamer, TokensIteratorStreamer, prepare_generation_config

# =========== hyf_edit ============
import re
_C_TAG_RE = re.compile(r"<C(\d+)>")
_STMT_OPEN_RE = re.compile(r"<statement>")
_STMT_CLOSE_RE = re.compile(r"</statement>")
# =========== hyf_edit ============

class _GenerationConfig(GenerationConfig):

    def __repr__(self) -> str:
        parameters = inspect.signature(self.to_json_string).parameters
        kwargs = {}
        if 'ignore_metadata' in parameters:
            kwargs['ignore_metadata'] = True
        gen_kwargs = json.loads(self.to_json_string(**kwargs))
        gen_kwargs.pop('transformers_version', None)
        return f'GenerationConfig({gen_kwargs})'


class PtEngine(InferEngine):

    def __init__(
            self,
            model_id_or_path: str,
            torch_dtype: Optional[torch.dtype] = None,
            *,
            adapters: List[str] = None,
            max_batch_size: int = 1,  # 0/1: no limit
            model_type: Optional[str] = None,
            use_hf: Optional[bool] = None,
            revision: Optional[str] = None,
            hub_token: Optional[str] = None,
            load_model: bool = True,
            # model kwargs
            attn_impl: Optional[str] = None,
            device_map: Optional[Union[str, Dict[str, Any]]] = None,
            task_type: Optional[str] = None,
            quantization_config=None,
            model_kwargs: Optional[Dict[str, Any]] = None,
            template: Optional[Template] = None,
            **kwargs):
        download_model = kwargs.pop('download_model', True)
        self.model, self.processor = get_model_tokenizer(
            model_id_or_path,
            torch_dtype,
            load_model=load_model,
            model_type=model_type,
            download_model=download_model,
            use_hf=use_hf,
            hub_token=hub_token,
            revision=revision,
            device_map=device_map,
            quantization_config=quantization_config,
            attn_impl=attn_impl,
            task_type=task_type,
            model_kwargs=model_kwargs,
            **kwargs)
        self.reranker_use_activation = kwargs.pop('reranker_use_activation', True)
        self.max_batch_size = max_batch_size
        if isinstance(adapters, str):
            adapters = [adapters]
        self.adapters = adapters or []
        for adapter in self.adapters:
            self._add_adapter(safe_snapshot_download(adapter, use_hf=use_hf, hub_token=hub_token))
        self._post_init(template)

    def _post_init(self, template=None):
        super()._post_init(template)
        self.engine = self.model  # dummy
        self.generation_config = getattr(self.model, 'generation_config', None)
        self._queue = Queue()
        self._task_pool = {}
        self._task_thread = None

    def _start_infer_worker(self):
        self._task_thread = Thread(target=self._infer_worker, daemon=True)
        self._task_thread.start()

    def _fetch_infer_requests(self):
        while not self._queue.empty():
            infer_request, kwargs, queue = self._queue.get()
            template = kwargs['template']
            info = hashlib.sha256(pickle.dumps((kwargs['request_config'], template
                                                and template.template_meta))).hexdigest()
            if info not in self._task_pool:
                self._task_pool[info] = kwargs, []
            self._task_pool[info][1].append((infer_request, queue))
        if len(self._task_pool) == 0:
            return
        key, (kwargs, data) = next(iter(self._task_pool.items()))
        max_batch_size = self.max_batch_size
        if max_batch_size <= 0:
            max_batch_size = len(data)
        data, remain_data = data[:max_batch_size], data[max_batch_size:]
        if remain_data:
            self._task_pool[key] = kwargs, remain_data
        else:
            self._task_pool.pop(key)
        kwargs = kwargs.copy()
        kwargs['infer_requests'] = [d[0] for d in data]
        queue_list = [d[1] for d in data]
        return kwargs, queue_list

    def _infer_worker(self):
        while True:
            time.sleep(0.01)
            item = self._fetch_infer_requests()
            if item is not None:
                kwargs, queue_list = item
                request_config = kwargs['request_config']
                res_list_or_gen = self._infer(**kwargs)
                if request_config.stream:
                    finished = False
                    while not finished:
                        try:
                            res_list = next(res_list_or_gen)
                        except StopIteration:
                            finished = True
                            res_list = [None] * len(queue_list)
                        for (queue, loop), res in zip(queue_list, res_list):
                            asyncio.run_coroutine_threadsafe(queue.put(res), loop)
                else:
                    for (queue, loop), res in zip(queue_list, res_list_or_gen):
                        asyncio.run_coroutine_threadsafe(queue.put(res), loop)

    def _add_adapter(self, adapter_path: str, adapter_name: Optional[str] = None) -> None:
        self.model = Swift.from_pretrained(self.model, adapter_path, adapter_name)

    @classmethod
    def from_model_template(cls, model, template=None, *, max_batch_size: int = 1):
        self = super().__new__(cls)
        self.model = model
        self.processor = template.processor
        self.max_batch_size = max_batch_size
        self._post_init(template)
        return self

    def _prepare_generation_config(self, request_config: RequestConfig) -> _GenerationConfig:
        generation_config = prepare_generation_config(self.generation_config, request_config, self.tokenizer)
        generation_config.return_dict_in_generate = True
        if request_config.logprobs:
            generation_config.output_logits = True
        generation_config.num_return_sequences = request_config.n
        return _GenerationConfig(**generation_config.to_dict())

    def _add_stop_words(self, generation_config: _GenerationConfig, request_config: RequestConfig,
                        template_meta: TemplateMeta) -> None:
        stop_words = (request_config.stop or []) + template_meta.stop_words
        generation_config.stop_words = self._get_stop_words(stop_words)

    @staticmethod
    def preprocess_logits(batched_logits: Optional[List[torch.Tensor]], batched_generate_ids: torch.Tensor,
                          top_logprobs: Optional[int]):
        top_logprobs = top_logprobs or 1
        batch_size = batched_generate_ids.shape[0]
        if batched_logits is None:
            return None
        batched_logprobs = []
        for i in range(batch_size):
            logprobs_list = []
            generate_ids = batched_generate_ids[i]
            for j, logits in enumerate(batched_logits):
                token = generate_ids[j].item()
                logprobs = torch.log_softmax(logits[i], -1)
                tokens = [token] + logprobs.argsort(descending=True, dim=-1)[:top_logprobs].tolist()
                logprobs_list.append({token: logprobs[token].item() for token in tokens})
            batched_logprobs.append(logprobs_list)
        return batched_logprobs

    @staticmethod
    def _update_batched_logprobs(batched_logprobs: List[torch.Tensor], logits_streamer: Optional[LogitsStreamer],
                                 generate_ids: torch.Tensor, top_logprobs: int) -> None:
        seq_len = generate_ids.shape[1] - len(batched_logprobs[0])
        if logits_streamer is None or seq_len == 0:
            return

        res = []
        for i in range(seq_len):
            res.append(logits_streamer.queue.get())
        new_batched_logprobs = PtEngine.preprocess_logits(res, generate_ids[:, -seq_len:], top_logprobs)
        for logprobs, new_logprobs in zip(batched_logprobs, new_batched_logprobs):
            logprobs += new_logprobs

    def _infer_stream(self, template: Template, inputs: Dict[str, Any], *, generation_config: GenerationConfig,
                      adapter_request: Optional[AdapterRequest], request_config: RequestConfig,
                      **kwargs) -> Iterator[List[Optional[ChatCompletionStreamResponse]]]:

        if generation_config.num_beams != 1:
            error_msg = 'Streaming generation does not support beam search.'
            raise ValueError(error_msg)
        streamer = TokensIteratorStreamer()
        generate_kwargs = {
            'generation_config': generation_config,
            'streamer': streamer,
            **inputs,
        }
        adapter_names = self._get_adapter_names(adapter_request)
        if adapter_names is not None:
            generate_kwargs['adapter_names'] = adapter_names
        num_prompt_tokens = self._get_num_tokens(inputs)

        logits_streamer = None
        if generation_config.output_logits:
            generate_kwargs['logits_processor'] = LogitsProcessorList([LogitsStreamer()])

        def _model_generate(**kwargs):
            if is_torch_npu_available():
                torch.npu.set_device(self.model.device)
            template.generate(self.model, **kwargs)

        generate_kwargs = template.prepare_generate_kwargs(generate_kwargs, model=self.model)
        thread = Thread(target=_model_generate, kwargs=generate_kwargs)
        thread.start()
        batch_size = inputs['attention_mask'].shape[0]
        all_is_finished = False
        is_finished = [False] * batch_size
        infer_streamers = [InferStreamer(template) for _ in range(batch_size)]
        request_id_list = [f'chatcmpl-{random_uuid()}' for _ in range(batch_size)]
        token_idxs = [0] * batch_size

        raw_batched_generate_ids = None  # or torch.Tensor: [batch_size, seq_len]
        batched_logprobs = [[] for _ in range(batch_size)]
        while not all_is_finished:
            try:
                batched_tokens = next(streamer)
                if batched_tokens.ndim == 1:
                    batched_tokens = batched_tokens[:, None]

                raw_batched_generate_ids = torch.concat(
                    [batched_tokens]
                    if raw_batched_generate_ids is None else [raw_batched_generate_ids, batched_tokens],
                    dim=1)
            except StopIteration:
                all_is_finished = True

            batched_generate_ids = template.get_generate_ids(raw_batched_generate_ids, num_prompt_tokens)
            self._update_batched_logprobs(batched_logprobs, logits_streamer, batched_generate_ids,
                                          request_config.top_logprobs)

            res = []
            for i in range(batched_generate_ids.shape[0]):
                if is_finished[i]:
                    res.append(None)
                    continue
                generate_ids = batched_generate_ids[i]

                # ignore pad_token
                masks = generate_ids != self.tokenizer.pad_token_id
                generate_ids = generate_ids[masks].tolist()
                logprobs_list = None
                if batched_logprobs[i]:
                    logprobs_list = [logprobs for m, logprobs in zip(masks, batched_logprobs[i]) if m.item()]

                is_finished[i] = (
                    all_is_finished or is_finished[i]
                    or len(generate_ids) > 0 and generate_ids[-1] == self.tokenizer.pad_token_id)
                delta_text = infer_streamers[i].get_printable_text(generate_ids, is_finished[i])
                if not delta_text and not is_finished[i]:
                    res.append(None)
                    continue
                logprobs = self._get_logprobs(logprobs_list, generate_ids[token_idxs[i]:], request_config.top_logprobs)
                token_idxs[i] = len(generate_ids)

                usage_info = self._get_usage_info(num_prompt_tokens, len(generate_ids))
                toolcall = None
                if is_finished[i]:
                    toolcall = self._get_toolcall(template.decode(generate_ids), template)
                finish_reason = self._get_finish_reason(generation_config.max_new_tokens, usage_info.completion_tokens,
                                                        is_finished[i])

                choices = [
                    ChatCompletionResponseStreamChoice(
                        index=0,
                        delta=DeltaMessage(role='assistant', content=delta_text, tool_calls=toolcall),
                        finish_reason=finish_reason,
                        logprobs=logprobs)
                ]
                res.append(
                    ChatCompletionStreamResponse(
                        model=self.model_name, choices=choices, usage=usage_info, id=request_id_list[i]))
            if any(res):
                yield res

    def _get_adapter_names(self, adapter_request: Optional[AdapterRequest]) -> Optional[List[str]]:
        if adapter_request is None:
            if self._adapters_pool:
                return ['__base__']
            return
        adapter_name = adapter_request.name
        if adapter_name not in self._adapters_pool:
            self._adapters_pool[adapter_name] = adapter_request
            self._add_adapter(adapter_request.path, adapter_name)
        return [adapter_name]

    def _infer_forward(self, template: Template, inputs: Dict[str, Any], adapter_request: Optional[AdapterRequest],
                       request_config: RequestConfig, **kwargs):
        call_kwargs = {}
        top_logprobs = request_config.top_logprobs or 20
        adapter_names = self._get_adapter_names(adapter_request)
        if adapter_names is not None:
            call_kwargs['adapter_names'] = adapter_names
        num_prompt_tokens = self._get_num_tokens(inputs)
        inputs.pop('labels', None)
        output = self.model(**inputs, **call_kwargs)
        if hasattr(output, 'logits'):
            logits = output.logits
        elif 'last_hidden_state' in output:
            # embeddings
            logits = output['last_hidden_state']
        else:
            raise NotImplementedError('Only support `logits` or `hidden_state` in output.')

        if template.task_type == 'seq_cls':
            preds, logprobs = template.decode_seq_cls(logits, top_logprobs)
        elif template.task_type == 'prm':
            preds = template.decode_prm(inputs['input_ids'], logits)
            logprobs = [None] * len(preds)
        elif template.task_type == 'embedding':
            preds = logits
            logprobs = [None] * len(preds)
        elif template.task_type in ('reranker', 'generative_reranker'):
            if template.task_type == 'generative_reranker':
                # Qwen3-reranker like
                positive_token = os.environ.get('GENERATIVE_RERANKER_POSITIVE_TOKEN', 'yes')
                negative_token = os.environ.get('GENERATIVE_RERANKER_NEGATIVE_TOKEN', 'no')
                token_false_id = template.tokenizer.convert_tokens_to_ids(negative_token)
                token_true_id = template.tokenizer.convert_tokens_to_ids(positive_token)
                batch_scores = logits[:, -1, :]
                true_vector = batch_scores[:, token_true_id]
                false_vector = batch_scores[:, token_false_id]
                batch_scores = torch.stack([false_vector, true_vector], dim=1)
                batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
                preds = batch_scores[:, 1].exp()
            else:
                preds = logits
                if self.reranker_use_activation:
                    preds = F.sigmoid(preds)
            preds = preds.tolist()
            if not isinstance(preds[0], list):
                preds = [preds]
            logprobs = [None] * len(preds)
        else:
            raise ValueError(f'Unsupported task_type: {template.task_type}')

        res = []
        for i, pred in enumerate(preds):
            usage_info = self._get_usage_info(num_prompt_tokens, 1)
            if template.task_type == 'embedding':
                res.append(
                    EmbeddingResponse(
                        model=self.model_name,
                        usage=usage_info,
                        data=[EmbeddingResponseData(embedding=pred.to(torch.float32).cpu().numpy().tolist())]))
            else:
                choices = [
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role='assistant', content=pred, tool_calls=None),
                        finish_reason='stop',
                        logprobs=logprobs[i])
                ]
                res.append(ChatCompletionResponse(model=self.model_name, choices=choices, usage=usage_info))
        return res

    # ========= hyf_edit ==========
    def prompt_text_and_token_spans_from_ids(self, prompt_ids, tokenizer):
        """
        返回:
        prompt_text: str
        spans: List[(char_start, char_end)]  # 每个 prompt token 在 prompt_text 中对应的字符区间
        说明：严格基于 prompt_ids 的 decode 增量构造，保证 token 下标与 attention 完全一致。
        """
        spans = []
        pieces = []
        prev_text = ""
        for tid in prompt_ids:
            # 增量 decode：避免一次性 decode 导致很难把 token 对齐到字符位置
            pieces.append(int(tid))
            cur_text = tokenizer.decode(pieces, skip_special_tokens=False)
            # 新增部分就是本 token 对应的文本（在多数 BPE 下成立；特殊 token 也能覆盖）
            add = cur_text[len(prev_text):]
            s = len(prev_text)
            e = len(cur_text)
            spans.append((s, e))
            prev_text = cur_text
        return prev_text, spans

    def build_chunk_token_groups_from_prompt_text(self, prompt_text: str, token_spans):
        """
        只在 [Document Start] 与 [Document End] 之间切 chunk，避免最后一个 chunk 吃到问题。
        chunk 内容范围：[<Ck>结束, min(下一个<C*>开始, doc_end_start))
        """
        # 1) 找 Document 区间
        doc_start = prompt_text.find("[Document Start]")
        doc_end = prompt_text.find("[Document End]")
        if doc_start == -1:
            doc_start = 0
        else:
            doc_start = doc_start + len("[Document Start]")
        if doc_end == -1:
            doc_end = len(prompt_text)

        # 2) 只在 doc 区间内找 <Ck>
        tags = []
        for m in _C_TAG_RE.finditer(prompt_text):
            if doc_start <= m.start() < doc_end:
                tags.append((m.start(), m.end(), int(m.group(1))))
        if not tags:
            return {}

        # 3) chunk 内容字符范围：[tag_end, next_tag_start) 并截断到 doc_end
        ranges = []
        for idx, (s, e, cid) in enumerate(tags):
            next_s = tags[idx + 1][0] if idx + 1 < len(tags) else doc_end
            ranges.append((cid, e, min(next_s, doc_end)))

        # 4) char range -> token indices（基于 token_spans，严格与 prompt_ids 对齐）
        chunk2toks = {}
        for cid, cs, ce in ranges:
            toks = []
            for ti, (ts, te) in enumerate(token_spans):
                if te <= cs:
                    continue
                if ts >= ce:
                    break
                toks.append(ti)
            if toks:
                chunk2toks[cid] = toks
        return chunk2toks

    def aggregate_attn_to_chunks(self, attn_vec, chunk2toks, mode="mean"):
        out = {}
        for cid, toks in chunk2toks.items():
            if not toks:
                out[cid] = 0.0
                continue
            s = float(sum(attn_vec[t] for t in toks))
            out[cid] = s / len(toks) if mode == "mean" else s
        return out

    def gen_text_and_token_spans_from_ids(self, gen_ids, tokenizer):
        """
        和 prompt_text_and_token_spans_from_ids 同理：
        返回生成文本 gen_text，以及每个生成 token 对应的字符区间 spans。
        """
        spans = []
        pieces = []
        prev_text = ""
        for tid in gen_ids:
            pieces.append(int(tid))
            cur_text = tokenizer.decode(pieces, skip_special_tokens=False)
            s = len(prev_text)
            e = len(cur_text)
            spans.append((s, e))
            prev_text = cur_text
        return prev_text, spans

    def build_statement_token_groups_from_gen_text(self, gen_text: str, gen_token_spans):
        """
        返回：
        stmt_ranges: List[ (stmt_idx, char_start, char_end, stmt_text, citations) ]
        stmt2toks: Dict[stmt_idx -> List[token_idx_in_gen]]
        说明：
        - stmt_text 是 <statement> ... </statement> 内的“可读内容”（去掉 tag 与 cite）。
        - citations 是每个语句的引用，形式如：[1, 2, 3]。
        """
        # 1) 找所有 <statement>...</statement> 的整体区间
        opens = [m for m in _STMT_OPEN_RE.finditer(gen_text)]
        closes = [m for m in _STMT_CLOSE_RE.finditer(gen_text)]
        if not opens or not closes:
            return [], {}

        # 简单配对：按出现顺序配对（假设格式规范、不嵌套）
        pairs = []
        ci = 0
        for oi, om in enumerate(opens):
            # 找第一个在 open 之后的 close
            while ci < len(closes) and closes[ci].start() < om.end():
                ci += 1
            if ci >= len(closes):
                break
            cm = closes[ci]
            pairs.append((om.end(), cm.start()))  # 内容区间：open_end ~ close_start
            ci += 1

        # 2) 将每个 statement 的内容字符区间映射到 token 下标
        stmt2toks = {}
        stmt_ranges = []
        for stmt_idx, (cs, ce) in enumerate(pairs):
            toks = []
            for ti, (ts, te) in enumerate(gen_token_spans):
                if te <= cs:
                    continue
                if ts >= ce:
                    break
                toks.append(ti)
            if toks:
                stmt2toks[stmt_idx] = toks

            # 3) 提取 statement 的可读文本（去掉 <cite> 标签）
            raw = gen_text[cs:ce]
            raw = re.sub(r"<cite>.*?</cite>", "", raw, flags=re.DOTALL)  # 去掉 <cite> 标签
            raw = raw.strip()

            # 4) 解析引用（使用你定义的 `parse_citations` 方法）
            citations = self.parse_citations(gen_text[cs:ce])

            stmt_ranges.append((stmt_idx, cs, ce, raw, citations))  # 记录引用内容

        return stmt_ranges, stmt2toks

    def aggregate_chunk_attn_over_steps(self, attn_steps, step_indices, mode="mean"):
        """
        attn_steps: List[Dict[cid->score]]，长度=生成token数（或生成步数）
        step_indices: 属于某个 statement 的生成 token 下标列表
        返回：Dict[cid->aggregated_score]
        """
        if not step_indices:
            return {}

        # 收集所有 cid
        all_cids = set()
        for si in step_indices:
            all_cids.update(attn_steps[si].keys())

        out = {}
        for cid in all_cids:
            vals = [attn_steps[si].get(cid, 0.0) for si in step_indices]
            out[cid] = sum(vals) / len(vals) if mode == "mean" else sum(vals)
        return out

    def parse_citations(self, cite_text: str) -> List[int]:
        """
        解析 `<cite>` 标签中的引用，返回一个展开后的索引列表。
        如果 `<cite></cite>` 是空的，返回空列表。
        """
        # 正则表达式：匹配 [start-end] 格式的引用
        pattern = r"\[(\d+)-(\d+)\]"  # 匹配 [数字-数字] 的格式
        
        # 使用 re.findall 查找所有匹配项，返回的是 [(start1, end1), (start2, end2), ...]
        citations = re.findall(pattern, cite_text)
        
        # 将每个 [start-end] 展开为 [start, start+1, ..., end]
        citation_list = []
        for start, end in citations:
            citation_list.extend(range(int(start), int(end) + 1))  # 扩展为连续的数字
        
        return citation_list
    # ========= hyf_edit ==========

    def _infer_full(self, template: Template, inputs: Dict[str, Any], *, generation_config: GenerationConfig,
                    adapter_request: Optional[AdapterRequest], request_config: RequestConfig,
                    template_inputs) -> List[ChatCompletionResponse]:
        
        # hyf_edit 返回注意力
        generation_config.output_attentions = True
        self.model.set_attn_implementation("eager")

        # bos_token TODO: encoder-decoder
        generate_kwargs = {'generation_config': generation_config, **inputs}
        adapter_names = self._get_adapter_names(adapter_request)
        if adapter_names is not None:
            generate_kwargs['adapter_names'] = adapter_names
        num_prompt_tokens = self._get_num_tokens(inputs)
        generate_kwargs = template.prepare_generate_kwargs(generate_kwargs, model=self.model)
        output = dict(template.generate(self.model, **generate_kwargs))

        # hyf_edit 打印注意力
        attn_retrieval_head = []
        if "attentions" in output:
            attn = output["attentions"]
            layer_idx, head_idx = 22, 23
            for step_attn in attn:
                a = step_attn[layer_idx][0, head_idx, -1, :]
                attn_retrieval_head.append(a.detach().cpu().tolist())
                # a = step_attn[layer_idx][:, head_idx, -1, :]
                # attn_retrieval_head.append(a.detach().cpu().tolist())
                # print(
                #     f"[ATTN] layer={layer_idx}, head={head_idx}, "
                #     f"steps={len(attn_retrieval_head)}, "
                #     f"first_step_shape="
                #     f"(batch_size={len(attn_retrieval_head[0])}, "
                #     f"seq_len={len(attn_retrieval_head[0][0])}), "
                #     f"prompt_len={num_prompt_tokens}"
                # )

        output.pop('past_key_values', None)
        batched_generate_ids = output['sequences']
        batched_generate_ids = template.get_generate_ids(batched_generate_ids, num_prompt_tokens)
        template.debug_logger({'generate_ids': batched_generate_ids})  # debug
        batched_logprobs = self.preprocess_logits(
            output.get('logits'), batched_generate_ids, request_config.top_logprobs)

        res = []
        num_return_sequences = generation_config.num_return_sequences
        for i in range(inputs['attention_mask'].shape[0]):
            choices = []
            usage_info = self._get_usage_info(num_prompt_tokens, 0)
            for j in range(num_return_sequences):
                batched_index = i * num_return_sequences + j
                generate_ids = batched_generate_ids[batched_index]

                # ignore pad_token
                masks = generate_ids != self.tokenizer.pad_token_id
                generate_ids = generate_ids[masks].tolist()

                # ===== hyf_edit: extract token-level attention + aggregate to sentence-level =====
                attn_sent_matrix = None  # 最终想要的：out_sent x prompt_sent
                if "attentions" in output:
                    attn = output["attentions"]
                    layer_idx, head_idx = 22, 23

                    # 1) prompt_ids：batch=1，直接用 attention_mask 拿有效prompt（你说没有padding，但这样更稳）
                    prompt_ids = inputs["input_ids"][i]
                    if "attention_mask" in inputs:
                        prompt_ids = prompt_ids[inputs["attention_mask"][i].bool()]
                    prompt_ids = prompt_ids.tolist()
                    prompt_len = len(prompt_ids)

                    # 1.1) 从 prompt_ids 严格构造 prompt_text + token_spans（与 attention 完全对齐）
                    prompt_text, token_spans = self.prompt_text_and_token_spans_from_ids(prompt_ids, self.tokenizer)

                    # 1.2) 用 prompt_text 里的 <Ck> 定位 chunk，再映射回 token 下标
                    chunk2toks = self.build_chunk_token_groups_from_prompt_text(prompt_text, token_spans)
                    for cid, toks in sorted(chunk2toks.items()):
                        text = self.tokenizer.decode([prompt_ids[t] for t in toks], skip_special_tokens=False)
                        text = text.replace("\n", "\\n")

                    # 2) token-level attention：attn_steps[T][prompt_len]
                    attn_steps = []
                    for step_attn in attn:
                        # step_attn[layer_idx] 形状通常是 [1, H, 1, prompt_len]（你已验证最后一维=prompt_len）
                        a = step_attn[layer_idx][0, head_idx, -1, :].detach().cpu().tolist()  # batch固定1
                        attn_steps.append(self.aggregate_attn_to_chunks(a, chunk2toks))

                    # 3.1) 生成侧对齐：gen_text + gen_token_spans
                    gen_text, gen_token_spans = self.gen_text_and_token_spans_from_ids(generate_ids, self.tokenizer)

                    # 3.2) 按 <statement> 切 statement -> token indices
                    stmt_ranges, stmt2toks = self.build_statement_token_groups_from_gen_text(gen_text, gen_token_spans)

                    # 3.2) 对每个 statement，把它包含的 token steps 对应的 chunk-attn 再聚合
                    stmt_attn = []
                    for stmt_idx, cs, ce, stmt_text, citations in stmt_ranges:
                        toks = stmt2toks.get(stmt_idx, [])
                        chunk_attn = self.aggregate_chunk_attn_over_steps(attn_steps, toks, mode="mean")
                        stmt_attn.append({
                            "stmt_idx": stmt_idx,
                            "stmt_text": stmt_text,  # 语句的文本，去掉了 <cite> 标签
                            "chunk_attn": chunk_attn,  # 注意力分数（按 chunk 聚合）
                            "num_tokens": len(toks),
                            "citations": citations,  # 加入引用信息
                        })
                    # print("===== 聚合后的句子及其 attention =====")
                    # for stmt in stmt_attn:
                    #     stmt_text = stmt["stmt_text"]
                    #     chunk_attn = stmt["chunk_attn"]
                    #     citations = stmt["citations"]
                    #     print(f"语句 {stmt['stmt_idx']}:")
                    #     print(f"  句子: {stmt_text}")
                    #     print(f"  聚合后的注意力分数: {chunk_attn}")
                    #     print(f"  引用内容: {citations}")
                    #     print("---------------------------------------------------")
                    # ===== hyf_edit end =====

                logprobs_list = None
                if batched_logprobs is not None:
                    logprobs_list = [
                        logprobs for m, logprobs in zip(masks, batched_logprobs[batched_index]) if m.item()
                    ]

                logprobs = self._get_logprobs(logprobs_list, generate_ids, request_config.top_logprobs)
                usage_info = self._update_usage_info(usage_info, len(generate_ids))
                response = template.decode(generate_ids, template_inputs=template_inputs[i])
                finish_reason = self._get_finish_reason(generation_config.max_new_tokens, len(generate_ids), True)
                toolcall = self._get_toolcall(response, template)
                token_ids = generate_ids if request_config.return_details else None

                # ===== hyf_edit end =====
                # 组合生成的文本和 stmt_attn 信息
                response_dict = {
                    "generated_text": response,  # 原来的生成文本
                    "stmt_attn": stmt_attn  # 注意力信息
                }

                # 将字典转为 JSON 字符串
                response = json.dumps(response_dict, ensure_ascii=False)
                # ===== hyf_edit end =====

                choices.append(
                    ChatCompletionResponseChoice(
                        index=j,
                        message=ChatMessage(role='assistant', content=response, tool_calls=toolcall),
                        finish_reason=finish_reason,
                        logprobs=logprobs,
                        token_ids=token_ids))
            prompt_token_ids = None
            images_size = None
            if request_config.return_details:
                if 'input_ids' in inputs:
                    non_pad_indices = (inputs['input_ids'][i] != self.tokenizer.pad_token_id).nonzero()
                    if non_pad_indices.numel() > 0:
                        idx = non_pad_indices.min().item()
                        prompt_token_ids = inputs['input_ids'][i][idx:].tolist()
                if all(isinstance(image, Image.Image) for image in template_inputs[i].images):
                    images_size = [image.size for image in template_inputs[i].images]
            res.append(
                ChatCompletionResponse(
                    model=self.model_name,
                    choices=choices,
                    usage=usage_info,
                    prompt_token_ids=prompt_token_ids,
                    images_size=images_size))
        return res

    async def infer_async(
        self,
        infer_request: InferRequest,
        request_config: Optional[RequestConfig] = None,
        *,
        template: Optional[Template] = None,
        adapter_request: Optional[AdapterRequest] = None,
        pre_infer_hook=None,
    ) -> Union[ChatCompletionResponse, AsyncIterator[ChatCompletionStreamResponse]]:
        if request_config is None:
            request_config = RequestConfig()
        queue = asyncio.Queue()
        self._queue.put((infer_request, {
            'request_config': request_config,
            'template': template,
            'adapter_request': adapter_request,
            'pre_infer_hook': pre_infer_hook
        }, (queue, asyncio.get_event_loop())))
        await asyncio.sleep(0)
        if self._task_thread is None:
            self._start_infer_worker()
        if request_config.stream:

            async def _gen_wrapper():
                while True:
                    item = await queue.get()
                    await asyncio.sleep(0)
                    if item is None:
                        break
                    yield item

            return _gen_wrapper()
        else:
            return await queue.get()

    # Ensure `template._post_encode` has no gradient.
    @torch.inference_mode()
    def _infer(
        self,
        infer_requests: List[InferRequest],
        request_config: RequestConfig,
        *,
        template: Optional[Template] = None,
        adapter_request: Optional[AdapterRequest] = None,
        pre_infer_hook=None,
    ) -> Union[List[ChatCompletionResponse], Iterator[List[Optional[ChatCompletionStreamResponse]]]]:
        self.model.eval()
        request_config = deepcopy(request_config)
        if template is None:
            template = self.default_template
        if template.use_model:
            template.model = self.model

        if self.model_info.task_type == 'causal_lm':
            template.set_mode('pt')

        batched_inputs, error_list = self._batch_encode(
            infer_requests, template=template, strict=getattr(self, 'strict', True))
        if len(batched_inputs) > 0:
            template_inputs = [inputs.pop('template_inputs') for inputs in batched_inputs]
            inputs = to_device(template.data_collator(batched_inputs), self.model.device)
            template.debug_logger(inputs)  # debug
            if self.model.model_meta.is_multimodal:
                _, inputs = template.pre_forward_hook(self.model, None, inputs)
            if self.model_info.task_type == 'causal_lm':
                self.set_default_max_tokens(request_config, inputs)
                generation_config = self._prepare_generation_config(request_config)
                self._add_stop_words(generation_config, request_config, template.template_meta)
            else:
                generation_config = request_config

            kwargs = {
                'template': template,
                'inputs': inputs,
                'generation_config': generation_config,
                'adapter_request': adapter_request,
                'request_config': request_config,
                'template_inputs': template_inputs,
            }
            if pre_infer_hook:
                kwargs = pre_infer_hook(kwargs)
        else:
            kwargs = {}
        if request_config.stream:

            def _gen_wrapper():
                if len(kwargs) > 0:
                    for res in self._infer_stream(**kwargs):
                        yield self._add_error_list(res, error_list)
                else:
                    yield self._add_error_list([], error_list)

            return _gen_wrapper()
        else:
            if len(kwargs) > 0:
                infer_func = self._infer_forward if template.task_type in {
                    'seq_cls', 'prm', 'embedding', 'reranker', 'generative_reranker'
                } else self._infer_full
                res = infer_func(**kwargs)
            else:
                res = []
            return self._add_error_list(res, error_list)

    def infer(
        self,
        infer_requests: List[InferRequest],
        request_config: Optional[RequestConfig] = None,
        metrics: Optional[List[Metric]] = None,
        *,
        template: Optional[Template] = None,
        use_tqdm: Optional[bool] = None,
        adapter_request: Optional[AdapterRequest] = None
    ) -> List[Union[ChatCompletionResponse, Iterator[ChatCompletionStreamResponse]]]:
        if request_config is None:
            request_config = RequestConfig()
        if request_config.stream:
            return super().infer(
                infer_requests,
                request_config,
                metrics,
                template=template,
                use_tqdm=use_tqdm,
                adapter_request=adapter_request)
        # Has higher stability than calling super().infer
        if use_tqdm is None:
            use_tqdm = not request_config.stream and len(infer_requests) > 1
        prog_bar = tqdm(total=len(infer_requests), dynamic_ncols=True, disable=not use_tqdm)
        # If self.max_batch_size <= 0, then process all infer_requests at once.
        max_batch_size = self.max_batch_size
        if max_batch_size <= 0:
            max_batch_size = len(infer_requests)
        res = []
        i = 0
        while i < len(infer_requests):
            infer_requests_samples = infer_requests[i:i + max_batch_size]
            res += self._infer(
                infer_requests_samples, request_config, template=template, adapter_request=adapter_request)
            i += max_batch_size
            prog_bar.update(len(infer_requests_samples))
        prog_bar.close()
        self._update_metrics(res, metrics)
        return res
