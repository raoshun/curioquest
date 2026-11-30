"""scikit-learn 入門カリキュラム。

「機械学習を学びたいユーザー」が、題材データ（IRIS）に触りながら
セルを 1 つずつ実行して学べるシナリオをデータとして保持する。

設計方針:
- すべてのコードセルは「上から順番に実行すれば必ず動く」構成。
  練習問題も「0 を 2 に変える」のように、動くコードの改造で答えられる形にし、
  セルを全実行してもエラーにならないことをテストで保証する。
- 前のレッスンで定義した変数はセッション内に残っている前提で書ける
  （ノートブックと同じ。リセットされたら最初からやり直す運用）。
- Markdown セルは軽い書式（見出し・箇条書き・インラインコード・太字・リンク）のみ使い、
  UI 側で簡易レンダリングする。
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Cell:
    """ノートブックの 1 セル。kind は "markdown" または "code"。"""

    kind: Literal["markdown", "code"]
    source: str

    def to_dict(self) -> dict:
        return {"kind": self.kind, "source": self.source}


@dataclass
class Lesson:
    """1 コマぶんの実習。"""

    id: str
    title: str
    objective: str
    cells: list[Cell] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "objective": self.objective,
            "cells": [cell.to_dict() for cell in self.cells],
        }


@dataclass
class Course:
    """カリキュラム全体。"""

    title: str
    description: str
    # この教材が教えるライブラリ (pip パッケージ名)。空文字なら未指定 (サーバー環境で実行)。
    library: str = ""
    lessons: list[Lesson] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "description": self.description,
            "library": self.library,
            "lessons": [lesson.to_dict() for lesson in self.lessons],
        }


def _md(text: str) -> Cell:
    return Cell("markdown", textwrap.dedent(text).strip("\n"))


def _code(text: str) -> Cell:
    return Cell("code", textwrap.dedent(text).strip("\n"))


SKLEARN_COURSE = Course(
    title="scikit-learn ではじめる機械学習入門",
    library="scikit-learn",
    description=(
        "アヤメ（IRIS）データを題材に、Jupyter Notebook と同じようにセルを 1 つずつ実行しながら、"
        "scikit-learn の基本的な流れ（データの読み込み → 学習 → 予測 → 評価）を"
        "体で覚えるコースです。コードは好きなように書き換えて OK。"
        "実行ボタン（または Shift+Enter）でセルを動かしましょう。"
    ),
    lessons=[
        Lesson(
            id="01-welcome",
            title="1. 機械学習ってどんなもの？",
            objective="セルを実行して「プログラムにデータを見せると、法則を見つけてくれる」を体感する",
            cells=[
                _md(
                    """
                    ## 今日のテーマ:「ルールを書く」のではなく「例から見つけさせる」

                    通常のプログラミングでは、人間がルールを事細かに書きます。
                    例えば「花びらがこの長さより長ければアヤメ A」といった規則です。

                    機械学習は逆で、**たくさん例を見せるだけ**で、コンピュータが自分で
                    パターンを見つけ出します。「これはアヤメ A、これはアヤメ B」という
                    例を十分に示すと、その中の共通点や違いを拾い出し、新しいアヤメが来た
                    ときに種類を推測できるようになります。

                    まず、scikit-learn（サイキット・ラーン、略して sklearn）が使えるか
                    確かめましょう。**下のコードセルの ▶ をクリック**（またはコードを
                    クリックして **Shift+Enter**）すると、インストール済みの sklearn の
                    バージョンが表示されます。
                    """
                ),
                _code(
                    """
                    import sklearn

                    print('scikit-learn バージョン:', sklearn.__version__)
                    """
                ),
                _md(
                    """
                    動きましたか？ sklearn はインポート済みのライブラリなので、
                    このセッションの間は変数 `sklearn` を使い回せます。
                    次のセルでそれを確かめてみましょう。
                    """
                ),
                _code(
                    """
                    # 前のセルで import した sklearn が、まだ使えるか確認
                    print(type(sklearn))
                    """
                ),
                _md(
                    """
                    前のセルで作った変数が消えずに生き残っているのが、ノートブック型の
                    学習ツールの大事なポイントです。Jupyter Notebook と同じように、
                    何度でも実行し直したり、途中で書き換えたりできます。

                    今回の題材は **IRIS（アイリス）データ**。アヤメ科の花のデータで、
                    がく片と花びらの「長さと幅」の 4 つの測定値から、3 品種
                    （setosa / versicolor / virginica）のどれかを当てる、
                    機械学習の定番練習問題です。 sklearn に 150 件内蔵されています。
                    次のレッスンで中身を覗いてみましょう。
                    """
                ),
            ],
        ),
        Lesson(
            id="02-explore-iris",
            title="2. IRIS データを覗いてみよう",
            objective="データの中身（特徴・ターゲット）を確認し、散布図で分布を見る",
            cells=[
                _md(
                    """
                    ## まずデータを知る

                    学習を始める前に、使うデータをよく観察するのが鉄則です。
                    sklearn には IRIS データが内蔵されているので、読み込んで中身を見てみましょう。
                    """
                ),
                _code(
                    """
                    from sklearn.datasets import load_iris

                    iris = load_iris()
                    print('入力データの形（行, 列）:', iris.data.shape)
                    print('特徴の名前:', iris.feature_names)
                    print('ターゲット（品種）:', list(iris.target_names))
                    """
                ),
                _md(
                    """
                    `iris.data` が「入力となる測定値」（150 行 × 4 列）、
                    `iris.target` が「正解となる品種の数値コード」（0 = setosa、1 = versicolor、
                    2 = virginica）です。1 行ずつ表で見てみましょう。
                    """
                ),
                _code(
                    """
                    import pandas as pd

                    df = pd.DataFrame(iris.data, columns=iris.feature_names)
                    df['品種'] = iris.target_names[iris.target]
                    df.head(10)
                    """
                ),
                _code(
                    """
                    df.describe()
                    """
                ),
                _md(
                    """
                    ## 散布図で視覚化する

                    数字を眺めていても分かりにくいので、グラフにしてみましょう。
                    「がく片の長さ」と「がく片の幅」を軸にとると、品種ごとの違いが見える … かも？
                    """
                ),
                _code(
                    """
                    import matplotlib.pyplot as plt

                    # 品種ごとにマーカーと色を変えて散布図を書く
                    fig, ax = plt.subplots(figsize=(6, 4))
                    for i, name in enumerate(iris.target_names):
                        mask = iris.target == i
                        ax.scatter(
                            iris.data[mask, 0],   # がく片の長さ (cm)
                            iris.data[mask, 1],   # がく片の幅 (cm)
                            label=name,
                        )
                    ax.set_xlabel('sepal length (cm)')
                    ax.set_ylabel('sepal width (cm)')
                    ax.legend()
                    plt.show()
                    """
                ),
                _md(
                    """
                    ### 🔬 試してみよう

                    プロットする列を「花びら」に変えてみましょう。
                    `iris.data[mask, 0]` と `iris.data[mask, 1]` を、それぞれ
                    `iris.data[mask, 2]` と `iris.data[mask, 3]` に書き換えて実行してみてください。
                    （花びらの方が品種による差が大きいはずです）
                    """
                ),
                _code(
                    """
                    # ↑ のグラフの列番号を 2 と 3（花びらの長さ・幅）に変えてから実行してみよう
                    fig2, ax2 = plt.subplots(figsize=(6, 4))
                    for i, name in enumerate(iris.target_names):
                        mask = iris.target == i
                        ax2.scatter(
                            iris.data[mask, 0],
                            iris.data[mask, 1],
                            label=name,
                        )
                    ax2.set_xlabel('sepal length (cm)')
                    ax2.set_ylabel('sepal width (cm)')
                    ax2.legend()
                    plt.show()
                    """
                ),
                _md(
                    """
                    セトサ（setosa）は他の 2 品種からはっきり離れて、
                    バージカラー（versicolor）とバージニカ（virginica）は一部重なりながら
                    分布しています。

                    **「この位置に花がいたら、あなたはどの品種だと思います？」と聞かれたら、
                    もう予測できますよね。** 次のレッスンではこれをコンピュータにやらせます。
                    """
                ),
            ],
        ),
        Lesson(
            id="03-knn",
            title="3. 一番やさしいモデル: 近傍法 (KNN)",
            objective="モデルを作り、学習 (fit) し、予測 (predict) する流れを体験する",
            cells=[
                _md(
                    """
                    ## 近傍法（K-Nearest Neighbors, KNN）とは

                    「新しい花に似た（近い）既存の花」に投票してもらう方法です。
                    「この花に近い 3 件のうち 3 件が setosa だったら、この花は setosa」
                    と判定します。

                    - クラス名は `KNeighborsClassifier`
                    - 作るときに `n_neighbors`（何件で投票するか）を決める
                    - **学習する = `fit(入力, 正解)`**
                    - **予測する = `predict(入力)`**
                    """
                ),
                _code(
                    """
                    from sklearn.neighbors import KNeighborsClassifier
                    from sklearn.datasets import load_iris

                    # レッスン 2 を実行済みでも、もう 1 度読み込むだけで同じ状態になります。
                    # （どのレッスンも単独で動くように、必要な準備は各自の先頭に書いています）
                    iris = load_iris()

                    knn = KNeighborsClassifier(n_neighbors=3)
                    knn.fit(iris.data, iris.target)   # ここが「学習」！
                    """
                ),
                _md(
                    """
                    `fit` は「覚えさせた」だけで何も返しません。
                    何も表示されなくても失敗ではありません。
                    では「がく片 5.1, 3.5、花びら 1.4, 0.2」の花は何か予測させてみましょう。
                    """
                ),
                _code(
                    """
                    # 2 次元配列であることに注意（複数件まとめて渡せる構造）
                    new_flower = [[5.1, 3.5, 1.4, 0.2]]
                    predicted = knn.predict(new_flower)
                    predicted[0], iris.target_names[predicted[0]]
                    """
                ),
                _md(
                    """
                    ### 🔬 試してみよう

                    花びらが大きい花なら…？ 数値を書き換えて予測させてみましょう。
                    """
                ),
                _code(
                    """
                    new_flower2 = [[6.5, 3.0, 5.5, 2.0]]
                    p2 = knn.predict(new_flower2)
                    iris.target_names[p2[0]]
                    """
                ),
                _md(
                    """
                    ## データ全体で「学習 → 予測」させてみる

                    学習が終わったら、「自分」がどこまで当たっているか確かめたくなりますね。
                    `iris.data` 全体を `predict` に渡して答え合わせをしてみましょう。
                    """
                ),
                _code(
                    """
                    predictions = knn.predict(iris.data)
                    correct = (predictions == iris.target).sum()
                    print(f'{iris.target.size} 件中 {correct} 件正解')
                    print(f'正解率: {correct / iris.target.size:.1%}')
                    """
                ),
                _md(
                    """
                    97 % 超の高得点です！ …でもちょっと待ってください。
                    この計算、**「学習に使ったデータそのもの」で答え合わせをしています**。
                    暗記した通りのテストを解かせて「君は頭がいいね」と言っているようなもので、
                    モデルの実力（まだ見ていないデータに対する推測力）を測っていません。

                    次のレッスンで、この「カンニング入り成績」の落とし穴を解消します。
                    """
                ),
            ],
        ),
        Lesson(
            id="04-split",
            title="4. 正しく評価する: 訓練データとテストデータ",
            objective="train_test_split でテストデータを用意し、信頼できる精度を出す",
            cells=[
                _md(
                    """
                    ## 機械学習で最も大事なルール

                    > **学習に使ったデータで評価してはいけない。**

                    そこで、学習用（訓練データ）と評価用（テストデータ）を
                    事前に分けておきます。sklearn では `train_test_split` が定番です。
                    今回は「8 割 : 2 割」に分けます。
                    """
                ),
                _code(
                    """
                    from sklearn.model_selection import train_test_split
                    from sklearn.datasets import load_iris
                    import pandas as pd  # このレッスンの最後の比較表で使います

                    iris = load_iris()  # 単独で実行できるよう、毎回同じデータを準備
                    X_train, X_test, y_train, y_test = train_test_split(
                        iris.data, iris.target, test_size=0.2, random_state=42,
                    )
                    print('訓練データ:', len(X_train), '件')
                    print('テストデータ:', len(X_test), '件')
                    """
                ),
                _md(
                    """
                    `test_size=0.2` は全体の 2 割をテストに回す指定です。
                    `random_state` は乱数の種で、毎回同じ分け方にして結果を再現できるようにする
                    おまじないです。

                    テストデータは「本番の未知データ」なので、`fit` には絶対渡しません！
                    """
                ),
                _code(
                    """
                    from sklearn.neighbors import KNeighborsClassifier
                    from sklearn.metrics import accuracy_score

                    knn2 = KNeighborsClassifier(n_neighbors=3)
                    knn2.fit(X_train, y_train)      # 訓練データだけを見せて学習

                    from sklearn.metrics import accuracy_score

                    predictions_test = knn2.predict(X_test)
                    accuracy_score(y_test, predictions_test)
                    """
                ),
                _md(
                    """
                    ## n_neighbors を変えて比較してみよう

                    「投票に使う近傍の数」は、いくつか試して良さそうなのを選ぶのが普通です。
                    訓練データ上の精度とテストデータ上の精度を並べて比較しましょう。
                    """
                ),
                _code(
                    """
                    rows = []
                    for k in [1, 3, 5, 8, 15]:
                        m = KNeighborsClassifier(n_neighbors=k)
                        m.fit(X_train, y_train)
                        train_acc = accuracy_score(y_train, m.predict(X_train))
                        test_acc = accuracy_score(y_test, m.predict(X_test))
                        rows.append([k, f'{train_acc:.1%}', f'{test_acc:.1%}'])

                    pd.DataFrame(rows, columns=['n_neighbors', '訓練データ', 'テストデータ'])
                    """
                ),
                _md(
                    """
                    ### 考察

                    - `n_neighbors` を増やしすぎると、かえって命中率が下がり始めませんか？
                      遠い花まで投票に入れてしまうので、境界がぼやけます。
                    - 訓練データの精度が常にやや高く出ているのも注目ポイント。
                      この傾向はレッスン 6 の「過学習」に直結します。

                    近傍法をもっと詳しく知りたい人は
                    [公式の.neighbors ユーザーガイド（英語）](https://scikit-learn.org/stable/modules/neighbors.html)
                    をどうぞ。
                    """
                ),
            ],
        ),
        Lesson(
            id="05-error-analysis",
            title="5. 精度だけじゃ足りない: 混同行列で間違い方を見る",
            objective="正解率の落とし穴を知り、混同行列と precision/recall で間違い方を見る",
            cells=[
                _md(
                    """
                    ## 正解率 100 % 点のモデルも、万能ではない

                    「96 % あたるモデル A」と「94 % あたるモデル B」、どっちが良いでしょうか？
                    **何がどれだけ間違っているかを見ずに決めるのは危険です。**

                    例えば病気の判定で「健康 99 %、患病 1 %」のデータに対し、
                    「全員健康」としか言わないモデルは正解率 99 % です。
                    正解率はデータの偏りに左右される指標だと覚えておきましょう。

                    そこで登場するのが**混同行列（confusion matrix）**。
                    「正解 × 予測」の表で、どの品種をどの品種と間違えたかが一発で見えます。
                    """
                ),
                _code(
                    """
                    from sklearn.metrics import confusion_matrix
                    from sklearn.datasets import load_iris
                    from sklearn.model_selection import train_test_split
                    from sklearn.neighbors import KNeighborsClassifier
                    import pandas as pd

                    # ここへ直接飛んできた人向けの下準備（レッスン 4 の状態を作ります。
                    # 順番に実行してきた人にとっても同じ結果になるので、そのまま実行して OK）
                    iris = load_iris()
                    X_train, X_test, y_train, y_test = train_test_split(
                        iris.data, iris.target, test_size=0.2, random_state=42,
                    )
                    knn2 = KNeighborsClassifier(n_neighbors=3)
                    knn2.fit(X_train, y_train)

                    y_pred = knn2.predict(X_test)
                    cm = confusion_matrix(y_test, y_pred)
                    pd.DataFrame(
                        cm,
                        index=[f'正解: {n}' for n in iris.target_names],
                        columns=[f'予測: {n}' for n in iris.target_names],
                    )
                    """
                ),
                _md(
                    """
                    対角線（左上から右下）が正解で、それ以外のマスが「間違い」です。

                    IRIS では間違えるのはほぼ versicolor ⇔ virginica の境界だけ、と分かります。
                    レッスン 2 の散布図で「この 2 つは重なっている」と目視した、
                    あの領域が間違えポイントだったわけです！
                    """
                ),
                _code(
                    """
                    from sklearn.metrics import classification_report

                    report = classification_report(
                        y_test,
                        y_pred,
                        target_names=iris.target_names,
                        output_dict=True,
                    )
                    pd.DataFrame(report).loc[['precision', 'recall', 'f1-score', 'support']].T
                    """
                ),
                _md(
                    """
                    - **precision（適合率）**: 「versicolor と予測したうち、本当にその品種の割合」
                    - **recall（再現率）**: 「本物の versicolor のうち、正しく当てられた割合」
                    - **f1-score**: 両者の調和平均（バランスの良さ）
                    - **support**: その品種のテストデータ件数

                    「“ガンと予測した” うち本物のガンはどれくらい？」と
                    「“本物のガンの” うちガンと見つけられたのはどれくらい？」は別の話です。
                    目的によって大切にすべき指標が変わります。
                    """
                ),
                _md(
                    """
                    ### 🔬 試してみよう

                    混同行列を見たら、間違い方をもっと詳しく見たくなりませんか？
                    予測を間違ったテストデータだけを絞り出してみましょう。
                    """
                ),
                _code(
                    """
                    wrong = y_pred != y_test
                    for x, true_label, pred in zip(X_test[wrong], y_test[wrong], y_pred[wrong]):
                        true_name = iris.target_names[true_label]
                        pred_name = iris.target_names[pred]
                        print(f'{x} → 正解: {true_name}, 予測: {pred_name}')
                    """
                ),
            ],
        ),
        Lesson(
            id="06-overfitting",
            title="6. 過学習を体で覚える",
            objective="暗記しすぎると本番でできない『過学習』を、グラフと数値で実感する",
            cells=[
                _md(
                    """
                    ## 「覚えすぎたモデル」は本番で失敗する

                    試験前に過去問の答えを丸暗記した人は、よく似た問題なら解けますが、
                    見たことのない問題には答えられません。
                    モデルでも同じことが起きます。

                    **過学習（オーバーフィッティング）**: 訓練データにはほぼぴったり合うのに、
                    見たことのないデータではガクンと性能が下がる現象。

                    ここでは「x 座標から y の滑らかな曲線を学ぶ」タスクで、
                    多項式という道具を使って起こしてみます。
                    """
                ),
                _code(
                    """
                    import numpy as np
                    from sklearn.pipeline import Pipeline
                    from sklearn.preprocessing import PolynomialFeatures
                    from sklearn.linear_model import LinearRegression

                    # y = sin(x) にノイズを少し足したデータを作る
                    rng = np.random.default_rng(0)
                    x_demo = np.linspace(1.0, 6.7, 16)[:, np.newaxis]
                    y_demo = np.sin(2.0 * x_demo[:, 0]) + 0.3 * rng.standard_normal(16)

                    def fit_poly(degree):
                        # 多項式特徴量 → 線形回帰 のパイプラインを学習させる
                        return Pipeline([
                            ('poly', PolynomialFeatures(degree=degree)),
                            ('lin', LinearRegression()),
                        ]).fit(x_demo, y_demo)

                    m2 = fit_poly(degree=2)
                    m20 = fit_poly(degree=20)
                    print('2 つの曲線モデルができました')
                    """
                ),
                _code(
                    """
                    xx = np.linspace(1.0, 6.7, 200)[:, np.newaxis]
                    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
                    cases = [(axes[0], m2, 'degree=2（ほどほど）'),
                             (axes[1], m20, 'degree=20（暗記すぎ）')]
                    for ax, model, name in cases:
                        ax.scatter(x_demo, y_demo, color='black', label='学習データ')
                        ax.plot(xx, model.predict(xx), color='red', lw=2, label='学んだ曲線')
                        ax.axhline(0, color='gray', lw=0.5)
                        ax.set_title(name)
                        ax.legend()
                    fig.tight_layout()
                    plt.show()
                    """
                ),
                _md(
                    """
                    右の `degree=20`（赤い線）は、学習データの点を貫通するように
                    激しく波打っています。
                    学習データ上では完璧なのに、点と点の間では謎の暴れ方。
                    これが過学習の見た目です。

                    数値でも確かめましょう。学習データでの当たり方と、
                    ノイズなしの本物の曲線との差を比べます。
                    """
                ),
                _code(
                    """
                    from sklearn.metrics import r2_score

                    # 真の曲線（ノイズなし）を「見たことのないデータ」として使う
                    x_truth = np.linspace(1.0, 6.7, 100)[:, np.newaxis]
                    y_truth = np.sin(2.0 * x_truth[:, 0])

                    for name, model in [('degree=2 ', m2), ('degree=20', m20)]:
                        fit_r2 = r2_score(y_demo, model.predict(x_demo))
                        new_r2 = r2_score(y_truth, model.predict(x_truth))
                        print(f'{name}  学習データ: {fit_r2:6.2f}   未知データ: {new_r2:6.2f}')
                    """
                ),
                _md(
                    """
                    `degree=20` は学習データ評価では高く見えるのに（場合によっては高く、）、
                    未知データ評価では大きく落ち込むはずです。
                    **2 つの差が過学習のサイン**。

                    良いモデルとは「訓練データで高得点なモデル」ではなく
                    「見たことのないデータでも高得点なモデル」。
                    だから毎回「見せないデータ」を分けて成績表を作る必要があったのですね。

                    （R² は真の値をどれくらい再現できているかの指標です。1 が完璧、0 以下は壊滅的）
                    """
                ),
            ],
        ),
        Lesson(
            id="07-pipeline",
            title="7. パイプラインと交差検証で実戦の流儀",
            objective="処理を Pipeline で 1 つにまとめ、交差検証で安定した性能評価をする",
            cells=[
                _md(
                    """
                    ## 実戦では「処理の全体」を 1 つにまとめる

                    今回の学習の手順を思い出すと、
                    1. データを分ける
                    2. 特徴量をスケーリング（機種によって桁が違うと距離ベースのモデルは不利になる）
                    3. 学習 → 予測 → 評価

                    …と複数の処理が必要でした。これを毎回手で書いていると、
                    「分割前にスケーリングして情報漏れを起こす」バグをやりがちです。

                    sklearn では処理を **`Pipeline`（工程表）** にまとめてしまえば、
                    学習時も予測時も必ず同じ手順が守られます。
                    """
                ),
                _code(
                    """
                    from sklearn.pipeline import Pipeline
                    from sklearn.preprocessing import StandardScaler
                    from sklearn.datasets import load_iris
                    from sklearn.model_selection import train_test_split
                    from sklearn.neighbors import KNeighborsClassifier

                    # ここへ直接飛んできた人向けの下準備（レッスン 4 の状態を作ります。
                    # 順番に実行してきた人にとっても同じ結果になるので、そのまま実行して OK）
                    iris = load_iris()
                    X_train, X_test, y_train, y_test = train_test_split(
                        iris.data, iris.target, test_size=0.2, random_state=42,
                    )

                    model = Pipeline([
                        ('scale', StandardScaler()),   # 特徴量ごとに平均 0・標準偏差 1 に整える
                        ('knn', KNeighborsClassifier(n_neighbors=5)),
                    ])
                    model.fit(X_train, y_train)        # scaler → knn の順で自動実行
                    print(f'テスト精度: {model.score(X_test, y_test):.1%}')
                    """
                ),
                _md(
                    """
                    ## 1 回の分割は「まぐれ」を含む

                    レッスン 4 ではデータをランダムに 8:2 で分けました。
                    しかし「違う分け方でも同じ成績か？」は確かめていません。
                    1 通りの分け方にこだわるのは統計的に危険です。

                    そこで **交差検証（クロスバリデーション）**。
                    データを 5 つの部屋に分割し、1 つの部屋を順番にテスト役へ回して
                    5 回の成績の平均を出します。
                    """
                ),
                _code(
                    """
                    from sklearn.model_selection import cross_val_score

                    scores = cross_val_score(model, iris.data, iris.target, cv=5)
                    scores
                    """
                ),
                _code(
                    """
                    print('5 回のテスト精度:', [f'{s:.1%}' for s in scores])
                    print(f'平均: {scores.mean():.1%} ± {scores.std():.1%}')
                    """
                ),
                _md(
                    """
                    5 回の成績が ± 数 % 以内に収まっています。
                    この「ばらつき」込みで平均を見るのが、まぐれに惑わされない流儀です。

                    ## これで基本は全部そろいました！

                    1. データを読む・見る（散布図）
                    2. 学習 fit → 予測 predict
                    3. 訓練 / テストへの分割
                    4. 正解率・混同行列・precision / recall
                    5. 過学習のサイン
                    6. Pipeline + 交差検証

                    ### 🎓 卒業課題（自由研究）

                    IRIS 以外に sklearn 内蔵の **手書き数字データ `load_digits`**（画像 8×8、
                    10 クラス）で、同じ流れ（分割 → Pipeline 学習 → 交差検証 → テスト評価）を
                    試してみてください。下のセルは完成例です。
                    """
                ),
                _code(
                    """
                    from sklearn.datasets import load_digits
                    from sklearn.pipeline import make_pipeline
                    from sklearn.neighbors import KNeighborsClassifier

                    digits = load_digits()
                    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
                        digits.data, digits.target, test_size=0.25, random_state=0,
                    )
                    model_digits = make_pipeline(StandardScaler(), KNeighborsClassifier())
                    cv = cross_val_score(model_digits, Xd_tr, yd_tr, cv=5)
                    print(f'交差検証: {cv.mean():.1%} ± {cv.std():.1%}')
                    model_digits.fit(Xd_tr, yd_tr)
                    print(f'テスト精度: {model_digits.score(Xd_te, yd_te):.1%}')
                    """
                ),
                _md(
                    """
                    96 % 前後出ていれば大成功です。お疲れさまでした！

                    ### 次へ進むための資料
                    - [公式ユーザーガイド（英語）](https://scikit-learn.org/stable/user_guide.html):
                      各モデルの考え方と使い分けが丁寧に解説されています
                    - [API リファレンス](https://scikit-learn.org/stable/modules/classes.html):
                      クラスの引数の一覧。困ったらまず こちら を参照
                    - **リセット** ボタンを押すと、変数がまっさらな状態からこのコースをやり直せます

                    次のステップとしては、交差検証の中で `n_estimators` などを変えて比較する
                    **ハイパーパラメータ探索**（`GridSearchCV`）に挑戦するのがおすすめです。
                    """
                ),
            ],
        ),
    ],
)
