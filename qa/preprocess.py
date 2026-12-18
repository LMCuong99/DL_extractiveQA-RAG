from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple
import unicodedata

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - cho phép test tiền xử lý ở môi trường không cài torch
    torch = None  # type: ignore
    Dataset = object  # type: ignore


@lru_cache(maxsize=1)
def _get_vi_segmenter() -> Callable[[str], str]:
    """Nạp lười (lazy-load) bộ tách từ tiếng Việt pyvi cho PhoBERT."""
    try:
        from pyvi import ViTokenizer
    except ImportError as exc:
        raise ImportError(
            "PhoBERT yêu cầu tách từ tiếng Việt bằng thư viện `pyvi`. "
            "Hãy cài đặt bằng lệnh: pip install pyvi"
        ) from exc
    return ViTokenizer.tokenize


def is_phobert_tokenizer(tokenizer) -> bool:
    """
    Nhận diện tokenizer của PhoBERT (kể cả khi nạp từ Hugging Face Hub như `vinai/phobert-base-v2`
    hoặc nạp lại từ thư mục checkpoint `best_model/`).
    """
    cls_name = tokenizer.__class__.__name__.lower()
    name_or_path = str(getattr(tokenizer, "name_or_path", "")).lower()
    if "phobert" in cls_name or "phobert" in name_or_path:
        return True
    if not getattr(tokenizer, "is_fast", True):
        vocab = getattr(tokenizer, "encoder", None)
        if vocab is None and hasattr(tokenizer, "get_vocab"):
            try:
                vocab = tokenizer.get_vocab()
            except Exception:
                vocab = {}
        if isinstance(vocab, dict) and ("Việt_Nam" in vocab or "sinh_viên" in vocab):
            return True
    return False


def _strip_invisible_with_map(raw_text: str) -> Tuple[str, List[int]]:
    """
    Loại bỏ các ký tự điều khiển/định dạng vô hình (Unicode Cf/Cc như \\ufeff, \\u200e, \\u200b)
    trước khi tách từ bằng pyvi để tránh đứt từ hoặc lệch con trỏ, đồng thời giữ bảng ánh xạ
    từng vị trí ký tự của chuỗi sạch về chỉ số ký tự gốc trong `raw_text`.
    """
    clean_chars: List[str] = []
    clean_to_raw: List[int] = []
    for raw_idx, ch in enumerate(raw_text):
        if ch.isspace():
            clean_chars.append(" ")
            clean_to_raw.append(raw_idx)
        elif unicodedata.category(ch) in ("Cf", "Cc"):
            continue
        else:
            clean_chars.append(ch)
            clean_to_raw.append(raw_idx)
    return "".join(clean_chars), clean_to_raw


def align_segmented_words(
    raw_text: str,
    seg_fn: Optional[Callable[[str], str]] = None,
) -> List[Tuple[str, List[Tuple[int, int]]]]:
    """
    Tách từ tiếng Việt (vd: 'Thủ tướng' -> 'Thủ_tướng') và ánh xạ từng ký tự của mỗi từ đã tách
    về khoảng ký tự (raw_start, raw_end) trong chuỗi gốc `raw_text` (chưa tách từ).
    """
    if not raw_text or not raw_text.strip():
        return []

    clean_text, clean_to_raw = _strip_invisible_with_map(raw_text)
    if not clean_text.strip():
        return []

    segmenter = seg_fn if seg_fn is not None else _get_vi_segmenter()
    seg_text = segmenter(clean_text) if segmenter is not None else clean_text
    seg_words = seg_text.split()

    aligned: List[Tuple[str, List[Tuple[int, int]]]] = []
    pos = 0
    n = len(clean_text)

    for word in seg_words:
        while pos < n and clean_text[pos] == " ":
            pos += 1

        char_spans: List[Tuple[int, int]] = []
        for ch in word:
            if ch == "_":
                if pos < n and clean_text[pos] == "_":
                    r_idx = clean_to_raw[pos]
                    char_spans.append((r_idx, r_idx + 1))
                    pos += 1
                elif pos < n and clean_text[pos] == " ":
                    ws_start = pos
                    while pos < n and clean_text[pos] == " ":
                        pos += 1
                    char_spans.append((clean_to_raw[ws_start], clean_to_raw[pos - 1] + 1))
                else:
                    anchor = clean_to_raw[min(pos, n - 1)]
                    char_spans.append((anchor, anchor + 1))
            else:
                while pos < n and clean_text[pos] == " ":
                    pos += 1
                if pos < n and clean_text[pos] == ch:
                    r_idx = clean_to_raw[pos]
                    char_spans.append((r_idx, r_idx + 1))
                    pos += 1
                else:
                    found = clean_text.find(ch, pos, min(n, pos + 16))
                    if found == -1 and pos < n and clean_text[pos].lower() == ch.lower():
                        found = pos
                    if found != -1:
                        r_idx = clean_to_raw[found]
                        char_spans.append((r_idx, r_idx + 1))
                        pos = found + 1
                    else:
                        safe_p = min(pos, n - 1)
                        r_idx = clean_to_raw[safe_p]
                        char_spans.append((r_idx, r_idx + 1))
                        if pos < n and clean_text[pos] != " ":
                            pos += 1

        if char_spans:
            aligned.append((word, char_spans))

    return aligned


def tokenize_phobert_with_offsets(
    raw_text: str,
    tokenizer,
    seg_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """
    Tự cài đặt bộ sinh `input_ids` + `offset_mapping` cho PhoBERT (slow BPE tokenizer):
    1. Tách từ tiếng Việt bằng pyvi và giữ ánh xạ ký tự về `raw_text`.
    2. Chạy BPE (`@@`) trên từng từ đã tách, xử lý cả subword bị cắt lẫn `<unk>`,
       và cắt bỏ khoảng trắng thừa ở 2 đầu mỗi BPE span trên `raw_text`.
    """
    aligned_words = align_segmented_words(raw_text, seg_fn=seg_fn)
    if not aligned_words:
        return [], []

    unk_tok = getattr(tokenizer, "unk_token", "<unk>")
    all_bpe_tokens: List[str] = []
    all_offsets: List[Tuple[int, int]] = []

    for word, char_spans in aligned_words:
        bpe_pieces = tokenizer.tokenize(word)
        if not bpe_pieces:
            continue

        w_len = len(word)
        if len(bpe_pieces) == 1:
            raw_s, raw_e = char_spans[0][0], char_spans[-1][1]
            while raw_s < raw_e - 1 and raw_text[raw_s].isspace():
                raw_s += 1
            while raw_e > raw_s + 1 and raw_text[raw_e - 1].isspace():
                raw_e -= 1
            all_bpe_tokens.append(bpe_pieces[0])
            all_offsets.append((int(raw_s), int(raw_e)))
        else:
            w_idx = 0
            for p_idx, piece in enumerate(bpe_pieces):
                is_cont = (p_idx < len(bpe_pieces) - 1) and piece.endswith("@@")
                clean_p = piece[:-2] if is_cont else piece

                if piece == unk_tok and word[w_idx : w_idx + len(clean_p)] != clean_p:
                    if p_idx == len(bpe_pieces) - 1:
                        plen = max(1, w_len - w_idx)
                    else:
                        nxt_raw = bpe_pieces[p_idx + 1]
                        nxt_clean = (
                            nxt_raw[:-2]
                            if (p_idx + 1 < len(bpe_pieces) - 1 and nxt_raw.endswith("@@"))
                            else nxt_raw
                        )
                        nxt_pos = word.find(nxt_clean, w_idx + 1) if nxt_clean != unk_tok else -1
                        plen = (nxt_pos - w_idx) if nxt_pos != -1 else 1
                else:
                    plen = max(1, len(clean_p))

                start_c = min(w_idx, w_len - 1)
                end_c = min(max(w_idx + plen - 1, start_c), w_len - 1)
                raw_s = char_spans[start_c][0]
                raw_e = char_spans[end_c][1]
                w_idx = min(w_idx + plen, w_len)

                while raw_s < raw_e - 1 and raw_text[raw_s].isspace():
                    raw_s += 1
                while raw_e > raw_s + 1 and raw_text[raw_e - 1].isspace():
                    raw_e -= 1

                all_bpe_tokens.append(piece)
                all_offsets.append((int(raw_s), int(raw_e)))

    token_ids = list(tokenizer.convert_tokens_to_ids(all_bpe_tokens))
    return token_ids, all_offsets


def find_context_token_bounds(sequence_ids: List[Optional[int]]) -> Tuple[int, int]:
    """
    Tìm vị trí token đầu tiên và token cuối cùng thuộc về đoạn văn (context, có sequence_id == 1).
    Trong cả XLM-R và mBERT khi truyền tokenizer(question, context):
    - None: Các token đặc biệt (<s>, </s>, [CLS], [SEP], <pad>)
    - 0: Các token thuộc câu hỏi (question)
    - 1: Các token thuộc đoạn văn (context)
    """
    idx = 0
    while idx < len(sequence_ids) and sequence_ids[idx] != 1:
        idx += 1
    context_start = idx

    while idx < len(sequence_ids) and sequence_ids[idx] == 1:
        idx += 1
    context_end = idx - 1

    return context_start, context_end


def map_char_span_to_token_span(
    offsets: List[Tuple[int, int]],
    context_start: int,
    context_end: int,
    ans_start_char: int,
    ans_end_char: int,
    cls_index: int = 0,
) -> Tuple[int, int]:
    """
    Ánh xạ vị trí ký tự (ans_start_char, ans_end_char) sang vị trí token (start_pos, end_pos).
    Nếu đáp án không nằm TRỌN VẸN trong cửa sổ trượt hiện tại (nằm ngoài hoặc bị cắt giữa 2 cửa sổ),
    trả về (cls_index, cls_index).
    """
    if context_start > context_end:
        return cls_index, cls_index

    window_start_char = offsets[context_start][0]
    window_end_char = offsets[context_end][1]

    # Kiểm tra đáp án có nằm trọn vẹn trong cửa sổ hiện tại không
    if not (window_start_char <= ans_start_char and ans_end_char <= window_end_char):
        return cls_index, cls_index

    # Dịch từ trái sang phải để tìm token chứa ký tự bắt đầu của đáp án
    token_start = context_start
    while token_start <= context_end and offsets[token_start][0] <= ans_start_char:
        token_start += 1
    start_pos = token_start - 1

    # Dịch từ phải sang trái để tìm token chứa ký tự kết thúc của đáp án
    token_end = context_end
    while token_end >= context_start and offsets[token_end][1] >= ans_end_char:
        token_end -= 1
    end_pos = token_end + 1

    # Đảm bảo tính hợp lệ start_pos <= end_pos
    if start_pos > end_pos or start_pos < context_start or end_pos > context_end:
        return cls_index, cls_index

    return start_pos, end_pos


def _extract_gold_char_span(sample: Dict) -> Optional[Tuple[int, int]]:
    """Trích xuất (ans_start_char, ans_end_char) đã cắt khoảng trắng thừa cho mẫu có đáp án."""
    if bool(sample.get("is_impossible", False)):
        return None
    answers = sample.get("answers", {"text": [], "answer_start": []})
    if isinstance(answers, dict):
        ans_texts = answers.get("text", [])
        ans_starts = answers.get("answer_start", [])
    elif isinstance(answers, list) and len(answers) > 0:
        ans_texts = [a["text"] for a in answers if "text" in a]
        ans_starts = [a["answer_start"] for a in answers if "answer_start" in a]
    else:
        ans_texts, ans_starts = [], []

    if not ans_texts or not str(ans_texts[0]).strip():
        return None

    raw_text = str(ans_texts[0])
    ans_start_char = int(ans_starts[0])
    lstripped_text = raw_text.lstrip()
    ans_start_char += len(raw_text) - len(lstripped_text)
    clean_text = lstripped_text.rstrip()
    ans_end_char = ans_start_char + len(clean_text)
    return ans_start_char, ans_end_char


def _convert_samples_phobert(
    samples: List[Dict],
    tokenizer,
    max_len: int = 256,
    stride: int = 64,
    use_sliding_window: bool = True,
    is_training: bool = True,
    use_word_segment: bool = True,
    seg_fn: Optional[Callable[[str], str]] = None,
) -> List[Dict]:
    """
    Nhánh tiền xử lý tự cài đặt cho PhoBERT (và các slow tokenizer không có `return_offsets_mapping`):
    - Tự động giới hạn `max_len <= 256` cho PhoBERT (`max_position_embeddings = 258`).
    - Tách từ tiếng Việt bằng `pyvi` cho cả câu hỏi và đoạn văn, cache theo `context` (tăng tốc ~7 lần).
    - Tự ghép chuỗi cặp `<s> Q </s> </s> C_window </s>`, tự sinh cửa sổ trượt với `stride`,
      mask offset ngoài context về `(-1, -1)` và ánh xạ nhãn `(start_positions, end_positions)`.
    """
    if use_word_segment and max_len > 256:
        max_len = 256

    segmenter = (seg_fn if seg_fn is not None else _get_vi_segmenter()) if use_word_segment else (lambda s: s)

    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        probe = tokenizer.build_inputs_with_special_tokens([-100], [-200])
        q_pos = probe.index(-100)
        c_pos = probe.index(-200)
        prefix_ids = list(probe[:q_pos])
        mid_ids = list(probe[q_pos + 1 : c_pos])
        suffix_ids = list(probe[c_pos + 1 :])
    else:
        cls_tok_id = getattr(tokenizer, "cls_token_id", 0)
        cls_tok_id = 0 if cls_tok_id is None else int(cls_tok_id)
        sep_tok_id = getattr(tokenizer, "sep_token_id", 2)
        sep_tok_id = 2 if sep_tok_id is None else int(sep_tok_id)
        prefix_ids = [cls_tok_id]
        mid_ids = [sep_tok_id, sep_tok_id]
        suffix_ids = [sep_tok_id]

    num_special = len(prefix_ids) + len(mid_ids) + len(suffix_ids)
    pad_id = getattr(tokenizer, "pad_token_id", 1)
    pad_id = 1 if pad_id is None else int(pad_id)
    cls_id = getattr(tokenizer, "cls_token_id", 0)
    cls_id = 0 if cls_id is None else int(cls_id)

    ctx_cache: Dict[str, Tuple[List[int], List[Tuple[int, int]]]] = {}
    q_cache: Dict[str, List[int]] = {}
    features: List[Dict] = []

    for sample in samples:
        q_id = str(sample["id"])
        question = sample["question"].strip()
        context = sample["context"]

        if question not in q_cache:
            clean_q, _ = _strip_invisible_with_map(question)
            seg_q = segmenter(clean_q) if clean_q.strip() else ""
            q_bpe = tokenizer.tokenize(seg_q) if seg_q else []
            q_cache[question] = list(tokenizer.convert_tokens_to_ids(q_bpe)) if q_bpe else []
        q_ids = q_cache[question]

        max_q_tokens = max(16, (max_len - num_special) // 2)
        if len(q_ids) > max_q_tokens:
            q_ids = q_ids[:max_q_tokens]

        if context not in ctx_cache:
            ctx_cache[context] = tokenize_phobert_with_offsets(context, tokenizer, seg_fn=segmenter)
        ctx_ids, ctx_offsets = ctx_cache[context]

        max_ctx_len = max(1, max_len - num_special - len(q_ids))
        if (not use_sliding_window) or len(ctx_ids) <= max_ctx_len:
            win_ranges = [(0, min(len(ctx_ids), max_ctx_len))]
        else:
            eff_stride = min(max(0, stride), max_ctx_len - 1)
            step = max(1, max_ctx_len - eff_stride)
            win_ranges = []
            w_start = 0
            while w_start < len(ctx_ids):
                w_end = min(w_start + max_ctx_len, len(ctx_ids))
                win_ranges.append((w_start, w_end))
                if w_end >= len(ctx_ids):
                    break
                w_start += step

        gold_span = _extract_gold_char_span(sample) if is_training else None

        for win_idx, (w_start, w_end) in enumerate(win_ranges):
            win_ctx_ids = ctx_ids[w_start:w_end]
            win_ctx_offsets = ctx_offsets[w_start:w_end]

            unpadded_ids = prefix_ids + q_ids + mid_ids + win_ctx_ids + suffix_ids
            seq_len = len(unpadded_ids)
            pad_len = max(0, max_len - seq_len)

            input_ids = unpadded_ids + [pad_id] * pad_len
            attention_mask = [1] * seq_len + [0] * pad_len

            cls_index = input_ids.index(cls_id) if cls_id in input_ids else 0
            context_start = len(prefix_ids) + len(q_ids) + len(mid_ids)
            context_end = context_start + len(win_ctx_ids) - 1

            clean_offsets = (
                [(-1, -1)] * context_start
                + [(int(s), int(e)) for s, e in win_ctx_offsets]
                + [(-1, -1)] * (len(suffix_ids) + pad_len)
            )

            feature: Dict = {
                "example_id": q_id,
                "window_index": win_idx,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "cls_index": cls_index,
            }

            if is_training:
                if gold_span is None:
                    start_pos, end_pos = cls_index, cls_index
                    window_label = 2  # Impossible / NoAns thật
                else:
                    start_pos, end_pos = map_char_span_to_token_span(
                        offsets=clean_offsets,
                        context_start=context_start,
                        context_end=context_end,
                        ans_start_char=gold_span[0],
                        ans_end_char=gold_span[1],
                        cls_index=cls_index,
                    )
                    # Đảm bảo tuyệt đối mọi nhãn khác CLS đều nằm trên vị trí valid_mask == True (context)
                    if (start_pos != cls_index or end_pos != cls_index) and (
                        clean_offsets[start_pos][0] < 0 or clean_offsets[end_pos][0] < 0
                    ):
                        start_pos, end_pos = cls_index, cls_index
                    window_label = 1 if (start_pos == cls_index and end_pos == cls_index) else 0
                feature["start_positions"] = start_pos
                feature["end_positions"] = end_pos
                feature["window_labels"] = window_label

            feature["offset_mapping"] = clean_offsets
            features.append(feature)

    return features


def convert_samples_to_features(
    samples: List[Dict],
    tokenizer,
    max_len: int = 384,
    stride: int = 128,
    use_sliding_window: bool = True,
    is_training: bool = True,
    seg_fn: Optional[Callable[[str], str]] = None,
) -> List[Dict]:
    """
    Biến đổi danh sách mẫu dữ liệu QA thành danh sách các cửa sổ đặc trưng (features).
    - Tự động chuyển sang nhánh tự cài đặt `_convert_samples_phobert` (tách từ pyvi + ánh xạ offset BPE)
      khi phát hiện PhoBERT hoặc slow tokenizer không hỗ trợ `return_offsets_mapping`.
    - Giữ nguyên nhánh fast tokenizer cho XLM-R / mBERT.
    """
    is_phobert = is_phobert_tokenizer(tokenizer)
    if is_phobert or not getattr(tokenizer, "is_fast", True):
        return _convert_samples_phobert(
            samples=samples,
            tokenizer=tokenizer,
            max_len=max_len,
            stride=stride,
            use_sliding_window=use_sliding_window,
            is_training=is_training,
            use_word_segment=is_phobert,
            seg_fn=seg_fn,
        )

    features = []

    for sample in samples:
        q_id = str(sample["id"])
        question = sample["question"].strip()
        context = sample["context"]

        tokenized = tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=max_len,
            stride=stride if use_sliding_window else 0,
            return_overflowing_tokens=use_sliding_window,
            return_offsets_mapping=True,
            padding="max_length",
        )

        # Nếu tắt sliding window, chuẩn hóa đầu ra thành danh sách gồm 1 cửa sổ
        input_ids_list = tokenized["input_ids"]
        attn_mask_list = tokenized["attention_mask"]
        offsets_list = tokenized["offset_mapping"]
        token_type_ids_list = tokenized.get("token_type_ids")
        if not use_sliding_window:
            input_ids_list = [input_ids_list]
            attn_mask_list = [attn_mask_list]
            offsets_list = [offsets_list]
            if token_type_ids_list is not None:
                token_type_ids_list = [token_type_ids_list]

        gold_span = _extract_gold_char_span(sample) if is_training else None

        for win_idx in range(len(input_ids_list)):
            input_ids = input_ids_list[win_idx]
            attention_mask = attn_mask_list[win_idx]
            offsets = offsets_list[win_idx]
            sequence_ids = (
                tokenized.sequence_ids(win_idx)
                if use_sliding_window
                else tokenized.sequence_ids()
            )

            # Tìm vị trí token CLS (<s> trong XLM-R hoặc [CLS] trong mBERT luôn ở vị trí 0)
            cls_index = (
                input_ids.index(tokenizer.cls_token_id)
                if tokenizer.cls_token_id in input_ids
                else 0
            )
            context_start, context_end = find_context_token_bounds(sequence_ids)

            feature = {
                "example_id": q_id,
                "window_index": win_idx,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "cls_index": cls_index,
            }
            if token_type_ids_list is not None:
                feature["token_type_ids"] = token_type_ids_list[win_idx]

            # Lưu lại offset_mapping của riêng phần context (các phần khác gán (-1, -1))
            # để cả hàm loss có mask lẫn bước hậu xử lý không bao giờ rơi ra ngoài valid_mask
            clean_offsets = [
                (int(offsets[i][0]), int(offsets[i][1])) if sequence_ids[i] == 1 else (-1, -1)
                for i in range(len(offsets))
            ]

            if is_training:
                if gold_span is None:
                    start_pos, end_pos = cls_index, cls_index
                    window_label = 2  # Impossible / NoAns thật
                else:
                    start_pos, end_pos = map_char_span_to_token_span(
                        offsets=clean_offsets,
                        context_start=context_start,
                        context_end=context_end,
                        ans_start_char=gold_span[0],
                        ans_end_char=gold_span[1],
                        cls_index=cls_index,
                    )
                    if (start_pos != cls_index or end_pos != cls_index) and (
                        clean_offsets[start_pos][0] < 0 or clean_offsets[end_pos][0] < 0
                    ):
                        start_pos, end_pos = cls_index, cls_index
                    window_label = 1 if (start_pos == cls_index and end_pos == cls_index) else 0

                feature["start_positions"] = start_pos
                feature["end_positions"] = end_pos
                feature["window_labels"] = window_label

            feature["offset_mapping"] = clean_offsets

            features.append(feature)

    return features


class ViQuADDataset(Dataset):
    """
    Dataset PyTorch thuần bọc các features để đưa vào DataLoader huấn luyện.
    Khi `include_dual_head_fields=True`, cung cấp thêm `context_mask`, `cls_index` và `window_labels` (3 lớp)
    cho mô hình `SpanAwareDualHeadQA` (giữ nguyên đầu ra cũ khi dùng `AutoModelForQuestionAnswering`).
    """

    def __init__(
        self,
        features: List[Dict],
        is_training: bool = True,
        include_dual_head_fields: bool = False,
    ):
        self.features = features
        self.is_training = is_training
        self.include_dual_head_fields = include_dual_head_fields

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if torch is None:
            raise ImportError("Cần cài đặt PyTorch (`pip install torch`) để dùng ViQuADDataset.")
        feat = self.features[idx]
        item = {
            "input_ids": torch.tensor(feat["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(feat["attention_mask"], dtype=torch.long),
        }
        if "token_type_ids" in feat:
            item["token_type_ids"] = torch.tensor(feat["token_type_ids"], dtype=torch.long)
        if self.include_dual_head_fields:
            item["context_mask"] = torch.tensor(
                [o[0] >= 0 for o in feat["offset_mapping"]], dtype=torch.bool
            )
            item["cls_index"] = torch.tensor(int(feat.get("cls_index", 0)), dtype=torch.long)
        if self.is_training:
            item["start_positions"] = torch.tensor(feat["start_positions"], dtype=torch.long)
            item["end_positions"] = torch.tensor(feat["end_positions"], dtype=torch.long)
            if self.include_dual_head_fields and "window_labels" in feat:
                item["window_labels"] = torch.tensor(feat["window_labels"], dtype=torch.long)
        return item