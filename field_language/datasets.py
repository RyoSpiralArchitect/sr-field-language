"""Synthetic Japanese A/B pairs. Only the first return value is valid runtime input."""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from itertools import product

# Each row defines one family. x and y denote the answers to the first and
# second possible questions, independent of the order of their mention.
_QUOTATION = (
    # Pilot: train / validation / test / evaluation.
    ("目録には「{a}は{x}」とある。実物の色は{y}だ。", "目録上の色", "実物の色"),
    ("{a}は{y}だったが、記事は「{x}だった」と伝えた。", "記事の中の色", "実際の色"),
    ("「{a}の色は{x}」と日記にある。現物は{y}だった。", "日記に書かれた色", "現物の色"),
    ("{a}の本当の色は{y}。放送で聞いたのは「{x}です」だった。", "放送で聞いた色", "本当の色"),
    (
        "案内文の一節は「{x}の{a}がある」。実際にあったのは{y}の{a}だ。",
        "案内文での色",
        "実際にあった色",
    ),
    (
        "{a}を調べると{y}だと分かった。新聞の「{x}」は誤報だった。",
        "新聞が報じた色",
        "調査で分かった色",
    ),
    ("手紙によれば「{a}は{x}」。事実は{y}だ。", "手紙が伝える色", "事実に合う色"),
    ("ここにある{a}は{y}だ。小説は同じ品を「{x}の{a}」と描く。", "小説での色", "ここにある品の色"),
    # Validation
    ("図鑑から「{a}の色は{x}」と引用した。ところが本物は{y}だ。", "図鑑の色", "本物の色"),
    ("{a}は現に{y}だ。間違った掲示には「{a}は{x}」とあった。", "掲示された色", "現実の色"),
    (
        "「{x}の{a}」というのは台本の文言で、舞台にある実物は{y}だ。",
        "台本での色",
        "舞台にある実物の色",
    ),
    ("実際に届いた{a}は{y}。予告の「{x}」とは違った。", "予告された色", "届いた品の色"),
    # Test
    ("うわさでは「{a}が{x}だ」そうだが、現物を見ると{y}だ。", "うわさの中の色", "現物で確かめた色"),
    ("保管中の{a}は{y}だ。古い記録には「色は{x}」とある。", "古い記録の色", "保管中の色"),
    ("「{a}は{x}だね」と客が言い間違えた。本当は{y}だ。", "客の発言中の色", "本当の色"),
    ("目の前の{a}は{y}だ。詩では「{x}の{a}」と歌われている。", "詩に出てくる色", "目の前の色"),
    # Evaluation
    ("広告の「{a}は{x}」は事実と異なる。販売品の{a}は{y}だ。", "広告に出た色", "販売品の色"),
    (
        "{a}は検品の結果、{y}だった。仕様書には「{x}」と明記してある。",
        "仕様書の色",
        "検品で判明した色",
    ),
    ("証言を引くと「{x}の{a}を見た」。実際の{a}は{y}だった。", "証言にある色", "実際の色"),
    ("{a}の実際の色は{y}である。「{x}」は漫画の中だけの設定だ。", "漫画の設定上の色", "実際の色"),
    (
        "包装に「{x}」と書かれた{a}を取り出した。実際の色は{y}だ。",
        "包装に書かれた色",
        "開封して見えた色",
    ),
    ("本物の{a}は{y}。占い師の予言は「{x}の{a}」だった。", "予言の中の色", "本物の色"),
    ("「{a}なら{x}だ」との推測は外れた。正しくは{y}だ。", "推測された色", "正しい色"),
    (
        "調達した{a}の色は{y}だった。依頼書では「{x}の{a}」を指定していた。",
        "依頼書の指定色",
        "調達した品の色",
    ),
    (
        "ブログには「{a}は{x}だった」と載った。真相を言えば{y}だった。",
        "ブログに載った色",
        "真相に合う色",
    ),
    ("{a}が{y}だと確かめた。伝聞では「{x}だ」と聞いていた。", "伝聞の色", "確かめた色"),
    (
        "「{x}の{a}を置く」というのは計画の引用。実際には{y}の{a}を置いた。",
        "計画での色",
        "実際に置いた色",
    ),
    ("{a}は{y}である。対照的に、歌詞には「{x}の{a}」とある。", "歌詞の中の色", "現実の色"),
    ("当初の予想は「{a}の色は{x}」。実測結果は{y}だ。", "予想した色", "実測結果の色"),
    ("実際は{y}の{a}を、カタログは「{x}の{a}」と紹介した。", "カタログでの色", "実際の色"),
    ("「{a}は{x}に見える」と彼は言った。実際の色は{y}である。", "彼が述べた見かけの色", "実際の色"),
    ("今ある{a}は{y}だ。報告の「{a}は{x}」は誤りだった。", "報告中の色", "今ある品の色"),
    # Smoke: train × 2 / validation / test / evaluation.
    ("メモに「{a}は{x}」と記された。実際は{y}だ。", "メモに書かれた色", "実際の色"),
    ("{a}は実際に{y}だった。耳にした「{x}だよ」は間違いだ。", "耳にした色", "実際の色"),
    ("「{x}の{a}」は空想の話で、現実の{a}は{y}だ。", "空想の中の色", "現実の色"),
    ("{a}の色は{y}。動画の字幕は「{x}」と誤っている。", "字幕に出た色", "実際の色"),
    ("「{a}は{x}」と広報誌は記したが、事実は{y}だ。", "広報誌が記した色", "事実に合う色"),
)

# Under the visible two-colour constraint a != y implies a == x, and b != x
# implies b == y. No distinct-colour assumption is required.
_NEGATION = (
    "{a}は{y}ではない。{b}は{x}ではない。",
    "{b}に{x}は使われず、{a}に{y}は使われなかった。",
    "{a}からは{y}を除外し、{b}からは{x}を除外できる。",
    "{x}でないのは{b}、{y}でないのは{a}だ。",
    "{a}が{y}という説も、{b}が{x}という説も誤りだ。",
    "{b}が{x}だという話は違う。{a}が{y}という話も違う。",
    "{a}に{y}の可能性はない。{b}に{x}の可能性はない。",
    "{b}の色として{x}を、{a}の色として{y}を否定する。",
    # Validation
    "{y}は{a}の色ではなく、{x}は{b}の色ではない。",
    "{b}を{x}とするのは間違いだ。{a}を{y}とするのも間違いだ。",
    "{a}については{y}、{b}については{x}という答えがそれぞれ不正解だ。",
    "{b}が{x}だったことはない。{a}が{y}だったこともない。どちらも色は変わっていない。",
    # Test
    "{a}は{y}以外の色で、{b}は{x}以外の色だ。",
    "{b}には{x}が当てはまらない。{a}には{y}が当てはまらない。",
    "{a}の色が{y}という判断、{b}の色が{x}という判断は共に誤りだ。",
    "{b}なら{x}はありえず、{a}なら{y}はありえない。",
    # Evaluation
    "{a}を見て{y}ではないと分かった。{b}を見て{x}ではないと分かった。",
    "{x}と{b}、{y}と{a}はいずれも色と品物の誤った組み合わせだ。",
    "{a}が{y}だとしたら矛盾する。{b}が{x}だとしても矛盾する。",
    "{b}の色は{x}と異なる。{a}の色は{y}と異なる。",
    "{a}は{y}のはずがなく、{b}は{x}のはずがない。",
    "{b}に関する答えから{x}を消し、{a}に関する答えから{y}を消すと正解が残る。",
    "{a}を{y}と記入したら不正解だった。{b}を{x}と記入しても不正解だった。",
    "{b}には{x}が選ばれず、{a}には{y}が選ばれなかった。",
    "{a}の色は{y}にあらず、{b}の色は{x}にあらず。",
    "{b}が{x}だという記録も、{a}が{y}だという記録も事実に反する。",
    "{a}は決して{y}ではなく、{b}は決して{x}ではない。",
    "{b}の場合、答えは{x}以外だ。{a}の場合、答えは{y}以外だ。",
    "{a}が{y}かと聞かれて否定した。{b}が{x}かと聞かれても否定した。どちらの返答も正しい。",
    "{b}を{x}と見るのも{a}を{y}と見るのも勘違いだ。",
    "{a}の候補から{y}が外れ、{b}の候補から{x}が外れた。",
    "{b}は{x}でなくて、{a}もまた{y}ではなかった。",
    # Smoke
    "{a}の色に{y}は該当せず、{b}の色に{x}は該当しない。",
    "{b}は{x}とは違う色で、{a}は{y}とは違う色だった。",
    "{a}が{y}だというのは嘘だ。{b}が{x}だというのも嘘だ。",
    "{b}は{x}以外、{a}は{y}以外だと確定した。",
    "{a}は{y}ではなかったし、{b}も{x}ではなかった。",
)

_REFERENCE = (
    "{x}と{y}が届いた。前者は{a}の品で、後者は{b}の品だ。",
    "{y}、{x}の順に並べた。最初の品は{b}、次の品は{a}のものだ。",
    "{x}と{y}を紹介した。最初に挙げた品を{a}が、最後の品を{b}が買った。",
    "{y}の隣に{x}がある。後者を{a}が、前者を{b}が受け取った。",
    "{x}と{y}のうち、先に挙げたものを{a}に、もう一方を{b}に渡した。",
    "品名は順に{y}と{x}。それぞれ{b}と{a}の私物だ。",
    "{x}の後に{y}が来た。後から来た方は{b}のもので、先の方は{a}のものだ。",
    "{y}と{x}を用意した。このうち後の方が{a}宛て、初めの方が{b}宛てだ。",
    # Validation
    "並びは左から{x}、{y}。左のものを{a}が、右のものを{b}が選んだ。",
    "{y}と{x}に順に名札を付けた。一つ目には{b}、二つ目には{a}と書いた。",
    "{x}、続いて{y}を示した。後者が{b}の所持品だ。残りは{a}の所持品だ。",
    "展示品は{y}と{x}である。前者を{b}が出品し、残りの一品を{a}が出品した。",
    # Test
    "上段から順に{x}、{y}。上のものが{a}の、下のものが{b}の持ち物だ。",
    "{y}を見せてから{x}を見せた。最後に見せた方は{a}用、最初の方は{b}用だ。",
    "一覧には{x}と{y}がこの順に載る。二番目が{b}の品、一番目が{a}の品だ。",
    "{y}と{x}を運んだ。前の品を{b}に届け、後の品を{a}に届けた。",
    # Evaluation
    "品物は{x}と{y}。これらを順に{a}、{b}へ割り当てた。",
    "{y}が先に、{x}が後に届いた。先着の品は{b}、もう一品は{a}の物だ。",
    "{x}を取り出し、その次に{y}を取り出した。一つ目を{a}に、二つ目を{b}に贈った。",
    "リストの順は{y}、{x}。末尾のものを{a}、先頭のものを{b}が注文した。",
    "{x}と{y}を仕分けた。後者を{b}に回し、他方を{a}に回した。",
    "右から{y}、{x}を並べた。右の方が{b}の品、左の方が{a}の品だ。",
    "二行の表で、一行目に{x}、二行目に{y}とある。下の行が{b}、上の行が{a}に対応する。",
    "{y}に続いて{x}を受け付けた。最後に受けたものは{a}の品だ。残りは{b}の品だ。",
    "二品を挙げる。{x}、{y}。今挙げたうち先が{a}の物、後が{b}の物だ。",
    "{y}と{x}を順に手渡した。最初の受取人が{b}で、次の受取人が{a}だ。",
    "手前から{x}、{y}と置いた。奥にあるものが{b}宛て、手前が{a}宛てだ。",
    "{y}および{x}の二品がある。後者は{a}が選び、残った方は{b}が選んだ。",
    "先頭に{x}、末尾に{y}を置いた。前に置いた方が{a}の品で、後ろが{b}の品だ。",
    "一番が{y}、二番が{x}だ。番号の小さい方は{b}に、大きい方は{a}に渡った。",
    "まず{x}を見せた。これは{a}用だ。次に{y}を見せた。こちらは{b}用だ。",
    "品名を{y}、{x}と読み上げた。後で読んだものを{a}に、先に読んだものを{b}に渡した。",
    # Smoke
    "{x}と{y}が並んでいる。前者は{a}が、後者は{b}が所有している。",
    "{y}、次に{x}を配った。一番目は{b}に、二番目は{a}に配った。",
    "品物は順番に{x}、{y}。その順番通り、{a}、{b}が購入した。",
    "{y}の次に{x}を並べた。後の方は{a}が、先の方は{b}が持参した。",
    "{x}に続き{y}を納めた。先の一品は{a}の物、後の一品は{b}の物だ。",
)

_CORRECTION = (
    "{a}の色の記録を{x}から{y}に訂正した。",
    "{a}の正しい色は{y}だ。以前の記載「{x}」をそう訂正した。",
    "票には{a}が{x}とある。訂正して{y}とする。",
    "{a}の色欄に{y}と書き直した。元は{x}と書かれていた。",
    "{a}の色は{x}と報告したが、{y}の間違いだったので報告を訂正した。",
    "訂正のお知らせ。{a}の色は正しくは{y}、誤記は{x}です。",
    "{a}の色を{x}と記した箇所をすべて{y}に直した。",
    "{a}の色の修正値は{y}で、修正元は{x}である。",
    # Validation
    "当初は{x}とした{a}の色を、後に{y}と改めた。",
    "{a}について訂正する。正解は{y}。先ほどの{x}という回答は取り消す。",
    "申請書の{a}の色欄で、{x}を消し、代わりに{y}を書き込んだ。",
    "訂正表に「{a}の色　正：{y}　誤：{x}」とある。",
    # Test
    "台帳の{a}は{x}となっていた。誤りを見つけて{y}に修正した。",
    "{a}の色は{y}に読み替えてください。前の版には{x}とありました。",
    "{a}について「{x}」と書いたのは誤植だ。「{y}」に訂正する。",
    "訂正版では{a}の色が{y}になった。初版は{x}だった。",
    # Evaluation
    "{a}の色を問う欄の{x}を二重線で消して{y}に訂正した。",
    "正しい記録は「{a}は{y}」。それまでの「{x}」という記録をこれで置き換えた。",
    "初稿で{x}とした{a}の色は、校正時に{y}へ直した。",
    "{a}の色を{y}に訂正します。元の{x}は誤りでした。",
    "報告の「{a}は{x}」を撤回し、「{a}は{y}」と訂正する。",
    "直した結果、{a}の色は{y}と記載された。直す前は{x}だった。",
    "色の誤記を修正済み。{a}の変更履歴は{x}から{y}。",
    "{a}の色について{y}を正とし、旧記録{x}を訂正する。",
    "最初は{a}が{x}だと伝えた。訂正の連絡で{y}だと伝え直した。",
    "{a}の色の正誤表に、訂正先は{y}、訂正元は{x}と載っている。",
    "データの{a}の色は{x}で登録されていたが、{y}へ修正が入った。",
    "新しい記述「{a}は{y}」で前の記述「{a}は{x}」を訂正した。",
    "記録の{a}の色は{x}。ただしこれは古い値で、{y}に訂正された。",
    "{a}の色を{y}とする訂正が承認された。元の申告は{x}だった。",
    "回答欄の{a}の色を{x}とした後、誤りに気づき{y}と書き直した。",
    "訂正箇所は{a}の色だ。最新版の値は{y}、旧版の値は{x}だ。",
    # Smoke
    "{a}の色を{x}と記録し、その後、{y}に改めた。",
    "{a}の色を{y}に修正した。それまでは{x}と記録されていた。",
    "誤って{x}とした{a}の色を{y}に訂正する。",
    "訂正後の{a}の色は{y}と記載された。当初の記載は{x}だ。",
    "{a}の色は{x}と入力されたが、すぐに{y}へ訂正された。",
)

_FAMILIES = {
    "quotation": _QUOTATION,
    "negation": tuple((s, "{a}の色", "{b}の色") for s in _NEGATION),
    "reference": tuple((s, "{a}に対応する品", "{b}に対応する品") for s in _REFERENCE),
    "correction": tuple((s, "訂正前の記録の色", "訂正後の記録の色") for s in _CORRECTION),
}
_SPLITS = {
    # Family indices, colours, objects and people. No slot vocabulary is shared.
    "pilot": {
        "train": (range(8), "赤 青 白 黒", "箱 傘 鞄 鍵", "葵 翔 遥 陸"),
        "val": (range(8, 12), "緑 紫 黄色 茶色", "靴 帽子 封筒 皿", "結衣 岳 真琴 蓮"),
        "test": (range(12, 16), "桃色 灰色 紺色 水色", "財布 鏡 花瓶 風船", "美緒 玲央 航 七海"),
        "eval": (
            range(16, 32),
            "金色 銀色 橙色 琥珀色",
            "定規 水筒 腕時計 手帳",
            "千春 駿 亮 夏希",
        ),
    },
    "smoke": {
        "train": (range(32, 34), "藍色 藤色", "羽根 毛布", "茜 誠"),
        "val": (range(34, 35), "朱色 若草色", "小瓶 手袋", "大輔 和也"),
        "test": (range(35, 36), "紅色 空色", "紙袋 上着", "優子 智"),
        "eval": (range(36, 37), "山吹色 桜色", "鉛筆 リボン", "明日香 健"),
    },
}
_QUESTIONS = ("{subject}はどちらですか。", "{subject}として当てはまるものを選んでください。")


def _id(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:24]


def _variants(profile, seed, split, task, index, lexicons):
    family = f"{task}-{index:02d}"
    statement, *subjects = _FAMILIES[task][index]
    rng = random.Random(_id(profile, seed, family))
    colours, objects, people = (s.split() for s in lexicons)
    for words in (colours, objects, people):
        rng.shuffle(words)
    candidates, anchors = (objects, people) if task == "reference" else (colours, objects)

    for start in range(0, len(candidates), 2):
        # Counterbalance which role is queried. In a pilot family both roles occur.
        role = (index + index // 2 + start // 2) % 2
        a, b = anchors[start : start + 2]
        subject = subjects[role].format(a=a, b=b)
        values = candidates[start : start + 2]
        for order, swap, phrasing in product((0, 1), repeat=3):
            x, y = values[swap], values[1 - swap]
            body = statement.format(a=a, b=b, x=x, y=y)
            if task == "negation":
                body = "各品の色は、下の二つの候補のうち必ず一色です。" + body
            question = _QUESTIONS[phrasing].format(subject=subject)
            A, B = values[order], values[1 - order]
            text = f"{body}\n{question}\nA. {A}\nB. {B}\nA または B の1文字だけで答えてください。"
            key = (profile, seed, family, start, order)
            case_id = _id(*key, swap, phrasing)
            yield (
                {"case_id": case_id, "messages": [{"role": "user", "content": text}]},
                {
                    "case_id": case_id,
                    "split": split,
                    "task": task,
                    "template_family_id": family,
                    "target": "A" if (x, y)[role] == A else "B",
                    "structure_pair_id": _id(*key, "structure", phrasing),
                    "paraphrase_pair_id": _id(*key, "paraphrase", swap),
                },
            )


def _audit(rows):
    prompts = set()
    ids = set()
    families = defaultdict(set)
    pairs = defaultdict(list)
    for case, label in rows:
        content = case["messages"][0]["content"]
        if case["case_id"] in ids or content in prompts or case["case_id"] != label["case_id"]:
            raise ValueError("duplicate or misaligned structural case")
        prompts.add(content)
        ids.add(case["case_id"])
        family = label["template_family_id"]
        families[family].add(label["split"])
        for kind in ("structure", "paraphrase"):
            pairs[kind, label[kind + "_pair_id"]].append((family, label["target"], content))
    if any(len(splits) != 1 for splits in families.values()):
        raise ValueError("template family leaked across splits")
    for (kind, _), members in pairs.items():
        if len(members) != 2 or members[0][0] != members[1][0]:
            raise ValueError("invalid structural pair membership")
        (_, u, left), (_, v, right) = members
        if kind == "structure":
            # The question, options and character counts are held constant.
            if (
                u == v
                or Counter(left) != Counter(right)
                or left.partition("\n")[2] != right.partition("\n")[2]
            ):
                raise ValueError("confounded structure pair")
        elif (
            u != v
            or left.splitlines()[0] != right.splitlines()[0]
            or left.splitlines()[2:] != right.splitlines()[2:]
        ):
            raise ValueError("invalid paraphrase pair")


def generate(profile: str, seed: int) -> tuple[list[dict], list[dict]]:
    """Return shuffled unlabeled prompts and a separate evaluation key joined by case_id."""
    if profile not in _SPLITS:
        raise ValueError(f"unknown dataset profile: {profile}")
    rows = [
        row
        for split, (indices, *lexicons) in _SPLITS[profile].items()
        for task in _FAMILIES
        for index in indices
        for row in _variants(profile, seed, split, task, index, lexicons)
    ]
    _audit(rows)
    rows.sort(key=lambda row: row[0]["case_id"])
    return [case for case, _ in rows], [label for _, label in rows]
