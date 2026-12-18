import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForQuestionAnswering
from transformers.utils import ModelOutput


DUAL_HEAD_WEIGHTS_NAME = "dual_head.pt"
DUAL_HEAD_CONFIG_NAME = "dual_head_config.json"


def masked_log_softmax_torch(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Chuẩn hóa log-softmax ở độ chính xác float32 chỉ trên các vị trí hợp lệ (`mask == True`).
    Dùng `-1e4` thay vì `-1e9`: trong float32 `exp(-1e4) == 0.0` tuyệt đối, đồng thời tránh
    vọt loss lên `1e9` gây nổ NaN nếu dữ liệu nhiễu có nhãn lệch mask.
    """
    mask_bool = mask.bool()
    neg_large = torch.tensor(-1e4, dtype=torch.float32, device=logits.device)
    masked = torch.where(mask_bool, logits.float(), neg_large)
    return torch.log_softmax(masked, dim=-1)


def symmetric_kl_loss(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Tính Symmetric KL Divergence cho R-Drop (Liang et al., NeurIPS 2021) ở float32:
        KL_sym(P || Q) = 0.5 * [KL(P || Q) + KL(Q || P)]
                       = 0.5 * sum_i (p_i - q_i) * (log p_i - log q_i) >= 0.
    Nếu có `mask`, chỉ tính KL trên các token hợp lệ (`CLS + context`), các vị trí
    câu hỏi và `<pad>` đóng góp chính xác 0.0 (không sinh NaN/Inf).
    """
    if mask is not None:
        mask_bool = mask.bool()
        log_p = masked_log_softmax_torch(logits1, mask_bool)
        log_q = masked_log_softmax_torch(logits2, mask_bool)
        p = torch.where(mask_bool, log_p.exp(), torch.zeros_like(log_p))
        q = torch.where(mask_bool, log_q.exp(), torch.zeros_like(log_q))
        diff = torch.where(mask_bool, (p - q) * (log_p - log_q), torch.zeros_like(log_p))
    else:
        log_p = torch.log_softmax(logits1.float(), dim=-1)
        log_q = torch.log_softmax(logits2.float(), dim=-1)
        p = log_p.exp()
        q = log_q.exp()
        diff = (p - q) * (log_p - log_q)
    return 0.5 * diff.sum(dim=-1).mean()


@dataclass
class DualHeadQAOutput(ModelOutput):
    """Đầu ra tương thích hoàn toàn với Hugging Face `Trainer` và `predict_logits`."""

    loss: Optional[torch.FloatTensor] = None
    start_logits: Optional[torch.FloatTensor] = None
    end_logits: Optional[torch.FloatTensor] = None
    window_logits: Optional[torch.FloatTensor] = None


class SpanAwareDualHeadQA(nn.Module):
    """
    Kiến trúc tự cài đặt: Span-Aware Dual-Head Extractive QA (3-class Window) + R-Drop.

    1. Nhánh 1 – Span-Aware Extraction Head:
       - Dự đoán `start_logits` bằng chiếu tuyến tính trực tiếp trên `CLS + context` (mask câu hỏi & `<pad>`).
       - Tổng hợp biểu diễn điểm bắt đầu kỳ vọng `g_start = sum_{i in valid} P_start(i) * h_i`.
       - Dự đoán `end_logits` có điều kiện theo `g_start`: kết hợp nhánh tuyến tính trực tiếp với
         nhánh tinh chỉnh `[h_j ; g_start ; h_j * g_start]` giúp giảm lỗi lệch biên đáp án.

    2. Nhánh 2 – Span-Aware 3-Class Window Verifier Head:
       - Trích xuất cặp vector đại diện ứng viên span trong đoạn văn `(u_s, u_e)` bằng soft-attention
         trên riêng vùng `context`.
       - Ghép đặc trưng tương tác `[h_cls ; u_s ; u_e ; u_s * u_e ; |u_s - u_e|]` để phân loại cửa sổ trượt
         thành 3 lớp tách biệt:
           * Lớp 0 (`HasSpan`)     : Câu hỏi có đáp án VÀ đáp án nằm trọn trong cửa sổ này.
           * Lớp 1 (`OutOfWindow`) : Câu hỏi có đáp án nhưng đáp án rơi vào cửa sổ trượt khác.
           * Lớp 2 (`Impossible`)  : Câu hỏi thực sự không có đáp án / bẫy đối kháng (`NoAns`).

    3. R-Drop (`rdrop_alpha > 0` khi `model.train()`):
       - Chạy 2 lượt forward với mặt nạ dropout độc lập và phạt độ lệch Symmetric KL trên cả 3 phân phối
         (`start`, `end` có mask `CLS + context`, và `3-class window`), giúp chống overconfidence ở các epoch cuối.
    """

    def __init__(
        self,
        encoder: nn.Module,
        win_loss_weight: float = 0.5,
        rdrop_alpha: float = 0.0,
        dropout_prob: Optional[float] = None,
        best_gamma: float = 0.35,
        win_rank_weight: float = 0.5,
    ):
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        hidden_size = int(self.config.hidden_size)
        if dropout_prob is None:
            dropout_prob = float(getattr(self.config, "hidden_dropout_prob", 0.1))

        self.dropout_prob = dropout_prob
        self.win_loss_weight = float(win_loss_weight)
        self.rdrop_alpha = float(rdrop_alpha)
        self.best_gamma = float(best_gamma)
        self.win_rank_weight = float(win_rank_weight)
        self.num_window_classes = 3

        self.dropout = nn.Dropout(dropout_prob)
        self.act = nn.GELU()

        # Nhánh 1: Start Head + Start-Conditioned End Head (có đường tắt tuyến tính ổn định gradient)
        self.start_linear = nn.Linear(hidden_size, 1)
        self.end_linear = nn.Linear(hidden_size, 1)
        self.end_proj = nn.Linear(hidden_size * 3, hidden_size)
        self.end_norm = nn.LayerNorm(hidden_size)
        self.end_refine = nn.Linear(hidden_size, 1)

        # Nhánh 2: Span-Aware 3-Class Window Verifier ([h_cls, u_s, u_e, u_s*u_e, |u_s-u_e|] -> 3 lớp)
        self.win_proj = nn.Linear(hidden_size * 5, hidden_size)
        self.win_norm = nn.LayerNorm(hidden_size)
        self.win_out = nn.Linear(hidden_size, self.num_window_classes)

        self._init_head_weights()

    def _init_head_weights(self) -> None:
        init_std = float(getattr(self.config, "initializer_range", 0.02))
        for module in (
            self.start_linear,
            self.end_linear,
            self.end_proj,
            self.end_refine,
            self.win_proj,
            self.win_out,
        ):
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        if hasattr(self.encoder, "gradient_checkpointing_enable"):
            if gradient_checkpointing_kwargs is not None:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )
            else:
                self.encoder.gradient_checkpointing_enable()

    def _single_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        cls_index: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and getattr(self.config, "type_vocab_size", 1) > 1:
            enc_kwargs["token_type_ids"] = token_type_ids

        enc_out = self.encoder(**enc_kwargs)
        seq_out = enc_out.last_hidden_state  # (B, L, H)
        bsz, seq_len, _ = seq_out.shape

        if context_mask is not None:
            ctx_mask = context_mask.bool()
        else:
            ctx_mask = attention_mask.bool().clone()
            ctx_mask[:, 0] = False

        valid_mask = ctx_mask.clone()
        if cls_index is not None:
            cls_idx = cls_index.long().clamp(0, seq_len - 1)
            valid_mask.scatter_(1, cls_idx.unsqueeze(1), True)
            batch_arange = torch.arange(bsz, device=seq_out.device)
            h_cls = seq_out[batch_arange, cls_idx]
        else:
            valid_mask[:, 0] = True
            h_cls = seq_out[:, 0, :]

        # 1. Start logits + biểu diễn điểm bắt đầu kỳ vọng g_start
        h_drop = self.dropout(seq_out)
        raw_start = self.start_linear(h_drop).squeeze(-1)  # (B, L)

        start_lp = masked_log_softmax_torch(raw_start, valid_mask)  # float32
        start_p = torch.where(valid_mask, start_lp.exp(), torch.zeros_like(start_lp))
        g_start = torch.bmm(start_p.unsqueeze(1), seq_out.float()).squeeze(1).to(seq_out.dtype)  # (B, H)

        # 2. Start-conditioned End logits (đường tắt tuyến tính + nhánh tương tác với g_start)
        g_exp = g_start.unsqueeze(1).expand_as(seq_out)
        end_cat = torch.cat([h_drop, g_exp, h_drop * g_exp], dim=-1)
        end_hid = self.act(self.end_norm(self.end_proj(end_cat)))
        raw_end = self.end_linear(h_drop).squeeze(-1) + self.end_refine(self.dropout(end_hid)).squeeze(-1)

        neg_large = torch.tensor(-1e4, dtype=torch.float32, device=seq_out.device)
        start_logits = torch.where(valid_mask, raw_start.float(), neg_large)
        end_logits = torch.where(valid_mask, raw_end.float(), neg_large)

        # 3. Span-Aware 3-Class Window Head (attentive pooling riêng trên vùng context)
        has_ctx = ctx_mask.any(dim=-1, keepdim=True)
        safe_ctx_mask = torch.where(has_ctx, ctx_mask, valid_mask)

        s_ctx_lp = masked_log_softmax_torch(raw_start, safe_ctx_mask)
        e_ctx_lp = masked_log_softmax_torch(raw_end, safe_ctx_mask)
        s_ctx_p = torch.where(safe_ctx_mask, s_ctx_lp.exp(), torch.zeros_like(s_ctx_lp))
        e_ctx_p = torch.where(safe_ctx_mask, e_ctx_lp.exp(), torch.zeros_like(e_ctx_lp))

        u_s = torch.bmm(s_ctx_p.unsqueeze(1), seq_out.float()).squeeze(1).to(seq_out.dtype)
        u_e = torch.bmm(e_ctx_p.unsqueeze(1), seq_out.float()).squeeze(1).to(seq_out.dtype)

        win_cat = torch.cat([h_cls, u_s, u_e, u_s * u_e, torch.abs(u_s - u_e)], dim=-1)
        win_hid = self.act(self.win_norm(self.win_proj(self.dropout(win_cat))))
        window_logits = self.win_out(self.dropout(win_hid)).float()  # (B, 3)

        return start_logits, end_logits, window_logits, valid_mask

    def _compute_task_loss(
        self,
        start_logits: torch.Tensor,
        end_logits: torch.Tensor,
        window_logits: torch.Tensor,
        start_positions: torch.Tensor,
        end_positions: torch.Tensor,
        window_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = start_logits.size(1)
        s_pos = start_positions.long().clamp(0, seq_len - 1)
        e_pos = end_positions.long().clamp(0, seq_len - 1)
        ce = nn.CrossEntropyLoss()

        span_loss = 0.5 * (ce(start_logits, s_pos) + ce(end_logits, e_pos))
        if window_labels is not None:
            win_loss = ce(window_logits, window_labels.long())
            return span_loss + self.win_loss_weight * win_loss
        return span_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        cls_index: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
        window_labels: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ) -> DualHeadQAOutput:
        s1, e1, w1, valid_mask = self._single_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            context_mask=context_mask,
            cls_index=cls_index,
        )

        loss = None
        out_s, out_e, out_w = s1, e1, w1

        if start_positions is not None and end_positions is not None:
            if self.training and self.rdrop_alpha > 0.0:
                s2, e2, w2, _ = self._single_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    context_mask=context_mask,
                    cls_index=cls_index,
                )
                loss1 = self._compute_task_loss(s1, e1, w1, start_positions, end_positions, window_labels)
                loss2 = self._compute_task_loss(s2, e2, w2, start_positions, end_positions, window_labels)
                ce_loss = 0.5 * (loss1 + loss2)

                kl_span = 0.5 * (
                    symmetric_kl_loss(s1, s2, mask=valid_mask)
                    + symmetric_kl_loss(e1, e2, mask=valid_mask)
                )
                if window_labels is not None:
                    kl_win = symmetric_kl_loss(w1, w2, mask=None)
                    kl_total = kl_span + self.win_loss_weight * kl_win
                else:
                    kl_total = kl_span

                loss = ce_loss + self.rdrop_alpha * kl_total
                out_s = 0.5 * (s1 + s2)
                out_e = 0.5 * (e1 + e2)
                out_w = 0.5 * (w1 + w2)
            else:
                loss = self._compute_task_loss(s1, e1, w1, start_positions, end_positions, window_labels)

        return DualHeadQAOutput(
            loss=loss,
            start_logits=out_s,
            end_logits=out_e,
            window_logits=out_w,
        )

    def head_state_dict(self) -> dict:
        return {
            "start_linear": self.start_linear.state_dict(),
            "end_linear": self.end_linear.state_dict(),
            "end_proj": self.end_proj.state_dict(),
            "end_norm": self.end_norm.state_dict(),
            "end_refine": self.end_refine.state_dict(),
            "win_proj": self.win_proj.state_dict(),
            "win_norm": self.win_norm.state_dict(),
            "win_out": self.win_out.state_dict(),
        }

    def load_head_state_dict(self, state: dict) -> None:
        self.start_linear.load_state_dict(state["start_linear"])
        self.end_linear.load_state_dict(state["end_linear"])
        self.end_proj.load_state_dict(state["end_proj"])
        self.end_norm.load_state_dict(state["end_norm"])
        self.end_refine.load_state_dict(state["end_refine"])
        self.win_proj.load_state_dict(state["win_proj"])
        self.win_norm.load_state_dict(state["win_norm"])
        self.win_out.load_state_dict(state["win_out"])

    def save_pretrained(self, save_directory: str) -> None:
        os.makedirs(save_directory, exist_ok=True)
        self.encoder.save_pretrained(save_directory)
        torch.save(self.head_state_dict(), os.path.join(save_directory, DUAL_HEAD_WEIGHTS_NAME))
        meta = {
            "architectures": ["SpanAwareDualHeadQA"],
            "dual_head": True,
            "num_window_classes": self.num_window_classes,
            "win_loss_weight": self.win_loss_weight,
            "rdrop_alpha": self.rdrop_alpha,
            "dropout_prob": self.dropout_prob,
            "best_gamma": self.best_gamma,
            "win_rank_weight": self.win_rank_weight,
        }
        with open(os.path.join(save_directory, DUAL_HEAD_CONFIG_NAME), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        win_loss_weight: Optional[float] = None,
        rdrop_alpha: Optional[float] = None,
        dropout_prob: Optional[float] = None,
    ) -> "SpanAwareDualHeadQA":
        meta_path = os.path.join(model_name_or_path, DUAL_HEAD_CONFIG_NAME)
        weights_path = os.path.join(model_name_or_path, DUAL_HEAD_WEIGHTS_NAME)
        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        # Bỏ lớp pooler dư thừa không nhận gradient của RoBERTa/XLM-R để tránh cảnh báo unused params
        cfg = AutoConfig.from_pretrained(model_name_or_path)
        add_pooler_kw = {}
        if getattr(cfg, "model_type", "") in ("roberta", "xlm-roberta", "camembert", "bert"):
            add_pooler_kw["add_pooling_layer"] = False
        try:
            encoder = AutoModel.from_pretrained(model_name_or_path, **add_pooler_kw)
        except TypeError:
            encoder = AutoModel.from_pretrained(model_name_or_path)

        model = cls(
            encoder=encoder,
            win_loss_weight=meta.get("win_loss_weight", 0.5) if win_loss_weight is None else win_loss_weight,
            rdrop_alpha=meta.get("rdrop_alpha", 0.0) if rdrop_alpha is None else rdrop_alpha,
            dropout_prob=meta.get("dropout_prob", dropout_prob),
            best_gamma=float(meta.get("best_gamma", 0.35)),
            win_rank_weight=float(meta.get("win_rank_weight", 0.5)),
        )
        if os.path.isfile(weights_path):
            try:
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(weights_path, map_location="cpu")
            model.load_head_state_dict(state)
        return model


def is_dual_head_checkpoint(model_name_or_path: str) -> bool:
    """Kiểm tra một thư mục checkpoint có phải là mô hình SpanAwareDualHeadQA đã lưu hay không."""
    return os.path.isdir(model_name_or_path) and os.path.isfile(
        os.path.join(model_name_or_path, DUAL_HEAD_WEIGHTS_NAME)
    )


def load_qa_model(
    model_name_or_path: str,
    dual_head: bool = False,
    win_loss_weight: Optional[float] = None,
    rdrop_alpha: Optional[float] = None,
):
    """
    Hàm nạp thống nhất cho cả `train.py`, `run_s6_extractive.py` và `demo/app.py`:
    - Tự động nạp `SpanAwareDualHeadQA` nếu `--dual_head` bật HOẶC trong thư mục checkpoint có `dual_head.pt`.
    - Ngược lại nạp `AutoModelForQuestionAnswering` chuẩn của Hugging Face.
    """
    if dual_head or is_dual_head_checkpoint(model_name_or_path):
        return SpanAwareDualHeadQA.from_pretrained(
            model_name_or_path,
            win_loss_weight=win_loss_weight,
            rdrop_alpha=rdrop_alpha,
        )
    return AutoModelForQuestionAnswering.from_pretrained(model_name_or_path)
