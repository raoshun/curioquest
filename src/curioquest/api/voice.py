"""音声送受信ターン API（03-architecture 12 の「音声を受け取る API」）。

音声バイト → 認識 → 対話ターン → 合成音の返却までを 1 リクエストで行う。
音声バイトは認識にのみ使い保存しない。認識できない場合は対話ターンを実行
せず 503 を返す（失敗した音声で利用時間を消費しない）。合成できない・合成に
失敗した場合は対話ターン結果を残した上で voice_available=false とし、
テキストの応答を届ける（テキスト第一優先）。
"""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException, Query, Request

from curioquest.api.deps import API, AppComponents, cq, day_or_today
from curioquest.api.schemas import TurnOut, VoiceOut, turn_out
from curioquest.audio import AudioError, voice_from_character
from curioquest.engine import TurnResult, match_candidate

logger = logging.getLogger("curioquest.api.voice")

# アップロード音声の上限。マイクは 60 秒までで、WAV 48kHz・16bit・モノでも
# 約 5.5MiB。余裕を見て 12MiB とし、超過は即座に 413 で弾く（メモリ枯渇防止）。
MAX_VOICE_BODY_BYTES = 12 * 1024 * 1024
_TOO_LARGE_DETAIL = "音声がが大きすぎて送れなかったよ。みじかい はなしで もういっかい ためして。"


async def _read_voice_body(request: Request) -> bytes:
    """サイズ上限付きで音声本文を読む。宣言値（Content-Length）・実測の両方を検査する。"""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > MAX_VOICE_BODY_BYTES:
        raise HTTPException(status_code=413, detail=_TOO_LARGE_DETAIL)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_VOICE_BODY_BYTES:
            raise HTTPException(status_code=413, detail=_TOO_LARGE_DETAIL)
    return bytes(body)


def add_voice_routes(app: FastAPI) -> None:
    """アプリへ音声ターン ルートを登録する（create_app から呼ぶ）。"""

    @app.post(f"{API}/sessions/{{session_id}}/voice", response_model=VoiceOut)
    async def post_voice(
        session_id: str,
        request: Request,
        seconds_spent: int = Query(default=0, ge=0, le=3600),
        day: str | None = Query(default=None),
        candidate_locked: bool = Query(default=False),
    ) -> VoiceOut:
        comp = cq(request)
        if comp.stt is None:
            raise HTTPException(status_code=503, detail="この設定では音声を入力できません")
        audio = await _read_voice_body(request)
        started = time.perf_counter()
        try:
            text = comp.stt.transcribe(audio)
        except AudioError as exc:
            logger.info(
                "voice_turn session=%s failed=stt stt_ms=%d", session_id, _elapsed_ms(started)
            )
            raise HTTPException(
                status_code=503,
                detail=f"音声認識に失敗したため発話を処理できませんでした: {exc}",
            ) from exc
        stt_ms = _elapsed_ms(started)

        started = time.perf_counter()
        result = _candidate_locked_turn(
            comp,
            session_id,
            text,
            seconds_spent=seconds_spent,
            day=day_or_today(day),
            candidate_locked=candidate_locked,
        )
        engine_ms = _elapsed_ms(started)

        started = time.perf_counter()
        turn = turn_out(result, candidates_enabled=comp.candidates_enabled)
        out = _voice_out(comp, turn, result.session.character_id)
        tts_ms = _elapsed_ms(started)

        logger.info(
            "voice_turn session=%s stt_ms=%d engine_ms=%d tts_ms=%d voice_available=%s",
            session_id,
            stt_ms,
            engine_ms,
            tts_ms,
            out.voice_available,
        )
        return out


def resolve_voice_transcript(
    comp: AppComponents, transcript: str, candidate_locked: bool
) -> tuple[str | None, str]:
    """候補限定音声モードで STT 文字列を (候補 ID, エンジンへ渡す文字列) へ写す。

    候補にぴったり当てはまるときだけ候補 ID を返す (08-voice-cache 13-2、Issue #7)。
    当てはまらない音声は意図として扱わず、空文字にして Engine の聞き直しへ逃がす
    （子どもの誤認識で対話を進めない）。モードが無効なら発話をそのまま通す。
    """
    if not (candidate_locked and comp.candidates_enabled):
        return None, transcript
    candidate = match_candidate(transcript)
    if candidate is None:
        return None, ""
    return candidate.id, transcript


def _candidate_locked_turn(
    comp: AppComponents,
    session_id: str,
    text: str,
    *,
    seconds_spent: int,
    day: str,
    candidate_locked: bool,
) -> TurnResult:
    """候補限定音声モードで 1 ターン処理する (voice ストリームと共通の写像を使う)。"""
    candidate_id, text = resolve_voice_transcript(comp, text, candidate_locked)
    if candidate_id is not None:
        return comp.engine.handle_candidate_turn(
            session_id, candidate_id, seconds_spent=seconds_spent, day=day
        )
    return comp.engine.handle_turn(session_id, text, seconds_spent=seconds_spent, day=day)


def _elapsed_ms(started: float) -> int:
    """perf_counter 開始時刻からの経過ミリ秒（ログ・計測用）。"""
    return int((time.perf_counter() - started) * 1000)


def _voice_out(comp: AppComponents, turn: TurnOut, character_id: str) -> VoiceOut:
    """応答テキストをキャラクターの声で合成する。できなければテキストだけで返す。"""
    if comp.tts is None:
        return VoiceOut.from_turn(turn, None, audio_error="この設定では音声出力を使えません")
    try:
        character = comp.store.get_character(character_id)
        wav = comp.tts.synthesize(turn.reply, voice_from_character(character))
    except AudioError as exc:
        return VoiceOut.from_turn(turn, None, audio_error=f"音声合成に失敗しました: {exc}")
    return VoiceOut.from_turn(turn, wav)
