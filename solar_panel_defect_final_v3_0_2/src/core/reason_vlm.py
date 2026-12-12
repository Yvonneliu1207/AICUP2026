#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reason_vlm.py — 用本地 llama-server(Qwen3-VL)為異常裁切生成根因文字。

三種 reason 模式(由 predict_submit.py 的 --reason-mode 選擇)：
  * retrieval：回傳該類別的語意代表句(reason_bank)。最穩、最快，BERTScore 通常已很高。
  * vlm      ：讓 VLM 看裁切影像自由生成根因。
  * hybrid   ：VLM + few-shot(在 prompt 放該類別數句參考 reason)，引導生成「在分佈內」
               的文字，兼顧貼合當前影像與參考風格。★ 推薦先試這個。

任何 VLM 失敗(連不上/逾時/回傳異常)都自動退回 retrieval，確保永遠有 reason、不留白
(空白 reason 在官方計 0 分)。只針對「異常裁切」呼叫，量不大。

僅用標準庫 urllib + json + base64，不需 openai 套件。
llama-server 端點為 OpenAI 相容 /v1/chat/completions，圖片以 data URI 內嵌。
"""
import base64, json, urllib.request
import cv2


DEFAULT_SYSTEM = "你是太陽能板瑕疵分析專家。根據影像，用一句精簡的繁體中文描述該模組異常的可能根因，只輸出該句，不要多餘說明。"


def _img_to_data_uri(rgb, quality=90):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def call_vlm(url, model, image_rgb, user_text, system=DEFAULT_SYSTEM,
             examples=None, timeout=60, max_tokens=128, temperature=0.2):
    """呼叫 llama-server /v1/chat/completions，回傳生成字串。失敗則丟例外。
    examples: [(範例影像或None, 範例reason字串)]；本函式只放文字範例(few-shot)。"""
    messages = [{"role": "system", "content": system}]
    # few-shot：把參考 reason 當助理示範(純文字，引導風格/用詞)
    if examples:
        demo = "以下是同類異常的根因描述範例，請模仿其用語與句式：\n" + \
               "\n".join(f"- {r}" for r in examples)
        messages.append({"role": "user", "content": demo})
        messages.append({"role": "assistant", "content": "了解，我會用相同風格描述。"})
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _img_to_data_uri(image_rgb)}},
        {"type": "text", "text": user_text},
    ]})
    payload = {"model": model, "messages": messages,
               "max_tokens": max_tokens, "temperature": temperature, "stream": False}
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    text = out["choices"][0]["message"]["content"].strip()
    # 只取第一行、去引號，避免多餘輸出
    text = text.splitlines()[0].strip().strip("「」\"'").strip()
    return text


class ReasonEngine:
    """統一介面：.reason(label, crop_rgb) -> str。
    mode=retrieval 忽略影像；mode=vlm/hybrid 呼叫 VLM，失敗退回 retrieval。"""
    def __init__(self, mode="retrieval", reason_bank=None, vlm_url=None,
                 vlm_model="Qwen3-VL-30B-A3B-Instruct", timeout=60,
                 n_fewshot=3, max_chars=200):
        self.mode = mode
        self.bank = reason_bank                     # ReasonBank 實例(predict_submit 內)
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.timeout = timeout
        self.n_fewshot = n_fewshot
        self.max_chars = max_chars
        self.user_text = "請用一句精簡的繁體中文描述此太陽能模組異常的可能根因。"
        self._fail = 0

    def _retrieval(self, label):
        return self.bank.get(label) if self.bank else ""

    def _fewshot_examples(self, label):
        if not self.bank:
            return []
        entry = self.bank.bank.get(label, {})
        reasons = entry.get("reasons", []) if isinstance(entry, dict) else []
        return reasons[: self.n_fewshot]

    def reason(self, label, crop_rgb):
        if self.mode == "retrieval" or not self.vlm_url or crop_rgb is None:
            return self._retrieval(label)
        try:
            examples = self._fewshot_examples(label) if self.mode == "hybrid" else None
            txt = call_vlm(self.vlm_url, self.vlm_model, crop_rgb, self.user_text,
                           examples=examples, timeout=self.timeout)
            if not txt:
                return self._retrieval(label)
            return txt[: self.max_chars]
        except Exception as e:
            self._fail += 1
            if self._fail <= 3:
                print(f"  [VLM] 呼叫失敗({e})，此筆退回 retrieval")
            return self._retrieval(label)
