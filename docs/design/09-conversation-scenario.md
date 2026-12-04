# 21. 定型文会話シナリオ（検討）

こどもの音声認識結果から軽い仕組みで話題を検出し、定型文のシナリオへ当てはめて
最初の応答を即座に返す。その応答を再生している裏側で、続きの会話を LLM が用意する。
抽出と再生は Pydantic モデルで型づけし、子ども画面は全文が揃うのを待たずに
ストリーミング表示する。本ドキュメントは方式の設計で、実装は 21-8 の段階分割に従う。

関連: 02-features.md 4-1(対話フロー)、03-architecture.md 12(API設計)、
08-voice-cache.md(定型文対話モードと音声キャッシュ)

## 21-1. 課題とめざす体験

現行のストリーミング(Issue #10、`api/streaming.py`)で、応答テキストと音声は
文単位に届き始めている。ただし LLM ターンでは、画面が応答を始めるまでにも
STT → エンジン → LLM の最初の生成待ちが発生する。定型文対話モード(Issue #7)で
確定済みの「LLM を呼ばない速さ」を、自由発話の話題の受け止めにも広げる。

めざす体験(タイムライン):

```text
子ども: 「ねえねえ、どうして夜空の星はピカピカ光るの?」
  ├─ ~0.5 秒: 「よい質問だね!ほしのおはなしだ。」(定型文・キャッシュ済み音声) を再生
  │            画面には受け止めの文字がすでに出ている
  ├─ 裏側:   話題=「ほし」のシナリオで続き(なぜなぜ 2 つ + ふりかえり質問)を LLM が生成
  └─ ~2 秒〜: 続きの文が画面と音声に中継ぎなく流れ、通常の対話へつながる
```

数秒の無反応が「聞いてもらえなかった」にならないことが目的である。定量目標
(最初の文字が出るまでの時間)は 21-9 の効果測定で決める。

## 21-2. 全体フロー

```mermaid
sequenceDiagram
    participant UI as 子ども画面
    participant API as voice/stream
    participant Eng as Engine
    participant BG as 続き生成タスク
    participant LLM as StructuredLLM

    UI->>API: 音声
    API->>API: STT
    API->>Eng: ターン(意図 + 話題ヒント)
    Eng->>Eng: 安全・終了などの確定判定(rules.py)
    Eng->>Eng: 話題検出(軽量・決定論) + シナリオ選択
    Eng-->>API: 最初のビート(定型文)
    API-->>UI: ack イベント + キャッシュ音声(即)
    Eng--)BG: 続きの生成を開始(会話状態・話題を引き渡す)
    BG->>LLM: ContinuationPlan を依頼(Pydantic 検証)
    LLM-->>BG: ビート単位でストリーム
    BG-->>API: ビート差分・音声セグメント(キュー合流)
    API-->>UI: beat / audio / turn イベント(逐次)
```

要点:

1. **即答するのは定型文だけ**。最初の応答(受け止め)は文章・音声とも事前準備済みで、
   LLM を 0 回で返す。08-voice-cache の固定応答と同じ保証を使う。
2. **続きは裏でつくる**。08-voice-cache 13-5 で「別テーマとして切り分け」とされた
   LLM 応答の先読みを、シナリオ(次の話題・分岐が決まっている)単位で実装する。
3. **割り込みは続きより早い**。こどもが先に話し出したら生成中の続きを捨て、
   新しい入力を優先する(21-5・21-6)。

現行との関係: 候補クリック(確定意図)は現行どおり LLM 0 回のままで対象外。
話題検出が動くのは自由発話のターンだけ。

## 21-3. 話題の軽量検出

検出は「速く、失敗しても害ゼロ」を徹底し、3 段構えにする。上から順に試し、
当たったものだけ使う。

| 段 | 手段 | 追加遅延 | 失敗時 |
|---|---|---|---|
| 1 | 候補テーブル照合・`rules.detect_intent` の意図語(既存) | ~0 | 次へ |
| 2 | 話題辞書(キーワード・同義語表)の正規化照合 | ~1ms | 次へ |
| 3 | 小型 LLM への短い構造化依頼(短めのタイムアウト) | ~200〜400ms | 「無話題」 |

- 3 段目を走らせるなら「最初の応答を返したあと」でよい。即答は 2 段目までで
  十分であり、3 段目の結果は続き生成の話題絞り込みに間に合えば役に立つ。
  初期実装は 1・2 段目だけとし、3 段目は効果を見て導入する。
- 話題は閉集合(トピック登録表)に限定する。未知の話題は「無話題」として、
  汎用の受け止め定型文 + 現行の通常ターンに落ちる。検出の失敗が誤答や停止に
  つながらない構造にする。
- STT 誤変換耐性は `candidates.normalize()` と同じ正規化を使い、誤検出の少ない
  複合語のみを語彙キーにする(05-safety-quality の音声認識の扱いと同一方針)。

### Pydantic による検出結果の型

```python
class TopicId(StrEnum):
    """話題の閉集合。Scenario.topics と同じ値域を使う。"""
    ANIMALS = "animals"
    SPACE = "space"
    DINOSAURS = "dinosaurs"
    WEATHER = "weather"
    VEHICLES = "vehicles"

class TopicMatch(BaseModel):
    topic: TopicId
    score: float = Field(ge=0.0, le=1.0)
    matched: tuple[str, ...] = ()  #当たった語彙(デバッグ・説明用)

class TopicDetection(BaseModel):
    """1 発話の話題検出結果。空リストは「どの話題とも断定できない」。"""
    topics: list[TopicMatch] = Field(default_factory=list)
    intent: ChildIntent = ChildIntent.NORMAL

    @property
    def primary(self) -> TopicId | None:
        return self.topics[0].topic if self.topics else None
```

3 段目を呼ぶときの出力検証にも同じモデルを使い、`StructuredLLM.complete()` の
`output_model` に渡す(不正な JSON は既存のリトライ・フォールバックに載る)。

## 21-4. 定型文シナリオ(シナリオテンプレート)

シナリオは「受け止め → 問い返し → 分岐」までの骨格を、レビュー済みの定型文だけで
組み立てる。分岐先は意図と話題の閉集合で示す。

### 構成モデル

```python
class BeatKind(StrEnum):
    ACK = "ack"            # こどもの発話の受け止め。必ず最初のビート
    QUESTION = "question"  # こどもに問い返す
    BRIDGE = "bridge"      # 続き生成までのつなぎ(「ちょっとまっててね」など)

class ScenarioBeat(BaseModel):
    id: str
    kind: BeatKind
    text: str                       # 全文レビュー済みの定型文
    slots: tuple[str, ...] = ()     # text 内の {{slot}} 名。固定部だけキャッシュする
    next: ScenarioBranch | None = None  # このビート後に期待する入力の分岐表

class ScenarioBranch(BaseModel):
    """こどもの発話を受けての分岐。既定(else_beat)を必須にし、未知入力を必ず吸収する。"""
    by_intent: dict[ChildIntent, str] = Field(default_factory=dict)
    by_topic: dict[TopicId, str] = Field(default_factory=dict)
    else_beat: str

class Scenario(BaseModel):
    id: str
    label: str                       # 保護者画面・ログ用の短い説明
    topics: frozenset[TopicId]       # このシナリオが受け持つ話題
    states: frozenset[DialogueState] # 出す対話状態(REVIEW/COMPLETE は対象外)
    start_beat: str
    beats: dict[str, ScenarioBeat]
```

- モデルは Python に置き、文言データは `engine/scenarios.py` に
  `Scenario.model_validate()` 済みの定数として持つ。候補テーブル
  (`engine/candidates.py`)と同じ流儀で、型検証が起動時に効く。
- `{{slot}}` のあるビート(「{{child_name}}ちゃん、」など)は補間部と固定部を
  分け、TTS キーには固定部だけを使う(08-voice-cache 13-5 の個人名のルール)。
  初期はスロットなしの全文固定だけでよい。

### シナリオの例(ほし)

```python
STAR_SCENARIO = Scenario(
    id="stars",
    label="星の話題",
    topics=frozenset({TopicId.SPACE}),
    states=CORE_STATES,
    start_beat="ack",
    beats={
        "ack": ScenarioBeat(
            id="ack",
            kind=BeatKind.ACK,
            text="よい問いだね!ほしのおはなし、いっしょに考えような。",
            next=ScenarioBranch(else_beat="question-observe"),
        ),
        "question-observe": ScenarioBeat(
            id="question-observe",
            kind=BeatKind.QUESTION,
            text="ねるまえに空を見上げるでしょ?星って、どんなふうに光って見える?",
            next=ScenarioBranch(
                by_intent={ChildIntent.DONT_KNOW: "hint-mini"},
                else_beat="continuation",  # 続きは生成が埋める(21-5)
            ),
        ),
        # 終了意図は分岐表に書かない。rules.py の確定判定(安全・終了定型文)が
        # シナリオより先に見る(21-2 の順序)。
    },
)
```

シナリオは「最初の受け止めと 1 つの問い返しまで」を持ち、それ以上は LLM の
続き生成に預ける。この責任の区切りを曖昧にしない。

## 21-5. 続きの生成(バックグラウンド)

こどもが受け止め文言を聞いている数秒間に、LLM が「このあと何を話すか」を
Pydantic モデル 1 つぶん生成する。

```python
class ContinuationBeat(BaseModel):
    text: str  # 子ども向けの短い文

class ContinuationPlan(BaseModel):
    """シナリオの続き。未レビュー文言なので再生前に禁止語検査を通す(21-5 末尾)。"""
    beats: list[ContinuationBeat] = Field(min_length=1, max_length=4)
    follow_up: str  # 最後に必ず子どもへ問い返す文
```

- 呼び出しは既存の `PydAIStructuredLLM`(PromptedOutput)を使い、ビートの区切りまで
  揃った `text` から順に再生する。JSON 全体待ちをしないため 21-7 のフィールド
  抽出ストリーマーを使う。
- **エンジンロックとの関係が最重要**。Engine はセッションごとに直列化するが、
  続き生成がゲートを持ったまま LLM を待つと、子どもの次の入力が止まる。生成中は
  ゲート持たず、生成物を「採用の瞬間」だけゲートを取って反映する。採用規則:
  1. こどもからの新しい入力がなく、対話状態も同じ → ビートを反映して再生キューへ。
  2. 新しい入力があった、または状態が変わった → 生成物を破棄(LLM 1 回分を捨てて
     正解を優先)。
  会話履歴には実際に再生されたビートだけを assistant メッセージとして残す。
- 安全: シナリオ文言はレビュー済みだが、続き生成文言は未レビュー。既存の人設
  プロンプトの制約に加えて、`rules.py` の危険語・禁止語の検査を適用し、
  ヒットしたビート以降は再生せず汎用の問い返しに切り替える。
- 音声は既存の `SentenceAssembler` で文単位合成し、現行のキュー合流
  (`_stream_events`)で流す。続きの音は LLM 依存なのでキャッシュしない
  (08-voice-cache 13-5)。

## 21-6. ストリーミング再生と子ども画面

### SSE プロトコル拡張

既存イベント(delta / audio / audio_error / turn / error)に次を足す。

| イベント | 内容 | 画面の動き |
|---|---|---|
| `ack` | `{beat_id, text}` 受け止めの定型文が確定 | 吹き出しに即表示(最初の文字待ちを消す) |
| `beat_delta` | `{text}` 続き生成のテキスト差分 | 吹き出しの続きに追記 |
| `beat` | `{index, text}` 続きの 1 ビート確定 | 文末の整形と区切りの確定 |
| `phase` | `{"phase": "canned" \| "thinking" \| "streaming"}` | 「かんがうち」表示の出し分け |

- audio は従来の `index` 順再生を、受け止め → 続きの順でそのまま使えるよう割り当てる。
- 最後の `turn`(確定応答)は従来どおり送る。画面は `ack` と各ビートの連結が
  `turn.reply` と一致する前提で、ズレたら turn を正として表示を置き換える。
- こどもが途中でお話し始めたとき: 画面側は AbortController でストリームを
  打ち切り、サーバー側は 21-5 の採用規則で生成物を棄却する(二段構え)。

### 子ども画面(index.html)

- **最初の文字を最速で**: ack を受けたら即座に吹き出しへ出す。現在の `streamed`
  追記とは別経路にし、「無反応 → 突然全文」を解消する。
- **再生中の待ち表示**: phase=thinking の間はキャラクターの「かんがうち」演出を
  出す。無言の数秒を「考えてくれている」に変える。
- **コマ送りの追いかけ表示**: 続きテキストは吹き出しが細かく飛びすぎないよう
  1 文単位で見せ、音声セグメントの再生位置とずれたら再生を優先する
  (音が先、文字があとからでもよい)。
- マイクボタン(録音開始)で既存のストリームを必ず中断できる状態にする。

## 21-7. Pydantic を駆使する要点

| 場面 | モデル | 効率化の内容 |
|---|---|---|
| 話題検出(3 段目) | `TopicDetection` | 出力検証と「未知は無扱い」を型で保証 |
| シナリオ定義 | `Scenario` / `ScenarioBeat` | 起動時検証で分岐の行き先切れ(else 漏れ)を防止 |
| 続き生成 | `ContinuationPlan` | ビート数の上限・最後の問いの必須を型で強制 |
| API・SSE | `TurnOut` への `scenario` フィールド追加 | 画面が候補と同じ型の受け止めで統一 |

ストリーミングのフィールド抽出は `ReplyFragmentExtractor` を一般化し、
`beats[*].text` など配列内のテキストフィールドを順に抽出する派生を増やす。
JSON 全体の到着を待たずに 1 文目の再生へ入れるので、体感は delta
ストリーミングと同等以上に速くなる。抽出に失敗しても `Completed` の検証済み
モデルで最終保証する現行設計はそのまま流用する。

## 21-8. 実装段階

08-voice-cache と同じく、小さく刻んで各段で検証する。

| 段階 | 内容 | 依存 |
|---|---|---|
| A | `TopicDetection` と話題辞書(1・2 段目のみ)。Engine に検出結果の保持を追加 | 現状 |
| B | `Scenario` モデルと 1 つ目のシナリオ(例: ほし)。自由発話で ack ビートを返す経路 | A |
| C | 続き生成タスクと採用規則(ゲートなし生成・採用時反映)。`ContinuationPlan` | B |
| D | SSE の ack/beat/phase と子ども画面(追いかけ表示・かんがうち演出) | B/C(ack だけは単独でも可) |
| E | 話題検出 3 段目(小型 LLM)と、実測に基づく語彙・シナリオの追加 | 効果測定 |

- テスト: 1・2 段目の検出と採用規則は決定論なので単体テスト。続き生成は
  `FakeStructuredLLM` にビートを指定し、採用・破棄・割り込みの 3 経路を固定する。
  ストリームは `test_api_streaming.py` の流儀で ack 優先と中断を検証する。
- 設定: `CURIOQUEST_SCENARIO=false` で全経路を現行の通常ターンへ戻せる
  (`CURIOQUEST_VOICE_CANDIDATES` と同じ役割の kill switch)。

## 21-9. 効果測定

1. ack を使うターンで「音声受信 → 最初の文字表示」の時間をログに区分別記録
   (既存の stt_ms/engine_ms/tts_ms に ack_ms・first_text_ms を追加)。
2. 話題検出のヒット率と、ヒット時のみ発生する続き生成の LLM 呼び出し回数。
3. こどもの割り込み率(続きを捨てた割合)。捨て率が高ければビート数の上限を
   下げるなどの調整根拠にする。

目標値は 1 の実測後に決める(現行の LLM ターンの初文字時間を基準に、半分以下を
当面の狙い目にする)。

---

## 検討まとめ

- 即答はレビュー済み定型文だけ、続きは裏で LLM がつくり、採用できなければ
  捨てる。失敗の形が「少し遅い・つなぎが噛み合わない」に限定され、誤答と停止を
  増やさない。
- 検出も分岐も閉集合と Pydantic の型検証で動かし、STT 誤認識は既存どおり
  「意図として扱わない」安全側に倒す。
- 08-voice-cache で切り分けた「LLM 応答の先読み」を、シナリオという足場のうえで
  実装するのが本方式の核心である。
