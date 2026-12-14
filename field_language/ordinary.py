"""Original synthetic Japanese calibration texts and short conversations."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

# Whole scenario and vocabulary banks are assigned to just one split. Each
# scenario pairs a verb phrase in plain form with eight compatible nouns.
_SCENARIOS = {
    "align": [
        ("菜園で{}を育てる", "トマト 枝豆 レタス 大根 パセリ カボチャ イチゴ ニンジン"),
        ("水族館で{}の動きを観察する", "イカ ウミガメ ラッコ クラゲ イルカ ペンギン アザラシ タコ"),
        ("音楽室で{}の練習をする", "ピアノ 合唱 ギター フルート バイオリン 木琴 太鼓 トランペット"),
        ("朝市で{}を売る", "パン はちみつ ジャム 焼き菓子 生花 茶葉 コーヒー豆 干し芋"),
        ("工房で木製の{}を作る", "棚 机 椅子 ベンチ 額縁 積み木 お盆 本立て"),
        ("体育館で{}の体験会を開く", "卓球 ダンス 体操 バドミントン ヨガ バレー バスケ なわとび"),
        ("古書店で{}を探す", "画集 旅行記 詩集 写真集 辞典 絵本 小説 伝記"),
        ("商店街で{}の写真を撮る", "看板 店先 街灯 路地 階段 店主 のれん 屋台"),
        ("会議で{}の改善案を話し合う", "受付 予約 研修 物流 照明 展示 接客 配送"),
        ("公園で{}をスケッチする", "噴水 遊具 銅像 花壇 時計塔 池 小道 芝生"),
        ("資料室で{}を整理する", "古地図 図面 会報 切り抜き 新聞 雑誌 配布物 議事録"),
        ("台所で{}を煮込む", "カレー シチュー おでん スープ 豆 豚肉 リンゴ 牛すじ"),
        ("放送室で{}を録音する", "朗読 校歌 校内放送 広告音声 連絡事項 物語 対談 インタビュー"),
        ("教室で{}の書き方を習う", "手紙 感想文 短歌 俳句 日誌 脚本 企画書 招待状"),
        ("自転車で{}まで出かける", "港 市場 灯台 駅前 博物館 川辺 運動場 図書館"),
        ("作業場で{}の手入れをする", "革靴 自転車 登山靴 テント ランタン 釣り具 楽器 家具"),
    ],
    "validation": [
        ("劇団で{}の役を演じる", "船長 王様 旅人 魔法使い 探偵 妖精 村人 画家"),
        ("海辺で{}を集める", "貝殻 流木 丸石 漂着物 海藻 砂 陶片 シーグラス"),
        ("文化祭で{}を出す", "焼きそば 綿菓子 かき氷 団子 たこ焼き クレープ ジュース ポップコーン"),
        ("編集部で{}の原稿を読む", "随筆 特集 社説 書評 連載 漫画 童話 コラム"),
    ],
    "calibration": [
        ("山里で{}の声を聞く", "ウグイス カッコウ キジ スズメ ヒバリ コマドリ ホトトギス フクロウ"),
        ("工場で{}の製造工程を見学する", "石けん 鉛筆 チーズ 布 タイル 和紙 醤油 ガラス"),
        ("駅で{}の案内を担当する", "乗り換え 始発 終電 改札口 時刻表 出口 落とし物 切符"),
        ("旅館で{}を用意する", "浴衣 座布団 茶器 布団 朝食 夕食 おしぼり 菓子"),
        ("科学館で{}の仕組みを学ぶ", "発電 振り子 虹 雲 歯車 電磁石 地震 月食"),
        ("庭先で{}を眺める", "梅 桜 菊 藤 ヒマワリ アジサイ コスモス チューリップ"),
        ("地域の集まりで{}を紹介する", "郷土料理 民話 祭り 名所 方言 歴史 工芸品 伝統行事"),
        ("スタジオで{}をデザインする", "ロゴ 名刺 ポスター チラシ 表紙 包装紙 しおり 絵葉書"),
    ],
}

# One line represents one message. Three-line forms include a previous reply.
_FORMS = {
    "align": (
        "{date}、{event}。準備に必要なものを教えてください。",
        "予定表には「{date}、{event}」とある。これを短い見出しにして。",
        "{event}ために、{date}はいつもより早く起きる。楽しみで眠れそうにない。",
        "日記の一節です。{date}は{event}。ここから続く文章を考えて。",
        "{date}、{event}予定です。\nどんなことが気になっていますか。\n初めてでも楽しめる工夫が知りたい。",
        "{event}のはいつにしよう。\n都合のいい日はありますか。\n{date}なら空いています。友達を誘う文を作って。",
        "今度、{event}つもりなんだ。\nいいですね。いつですか。\n{date}。その日の流れを一緒に考えて。",
        "予定を聞いてくれる？\nもちろんです。\n{date}は{event}んだ。何か助言はある？",
    ),
    "validation": (
        "私は{date}、仲間と{event}ことにした。この文を敬体に変えてほしい。",
        "町の掲示板に、{date}、{event}という知らせが出た。参加するとしたら何を尋ねたい？",
        "趣味の記録を残したいです。\n直近の活動を教えていただけますか。\n{date}、{event}んです。記録用の項目を提案してください。",
        "{event}計画を立てました。\n日程は決まっていますか。\nはい、{date}です。参加者への連絡を下書きしてください。",
    ),
    "calibration": (
        "こんな場面を思い描いてみた。{date}、一人の若者が{event}。どんな音がするだろう。",
        "{date}には{event}ことになっている。丁寧な言い方ならどうなるかな。",
        "短い記事を書く相談です。\nどんな出来事を取り上げますか。\n{date}、私たちが{event}様子を伝えます。書き出しを考えて。",
        "家族の一日を紹介したい。\n具体的な予定を聞かせてください。\n{date}は家族そろって{event}よ。子供向けに言い換えて。",
    ),
}
_DATES = {
    "align": "明日 今週末 来月 木曜日 火曜日 週明け 今度の休日 来週末",
    "validation": "あさって 次の連休 日曜日 金曜の午後 休み明け 月曜日 次の祝日 来週の水曜日",
    "calibration": "水曜日 土曜日 翌朝 月末 来週の初め 今週の金曜日 来月の初日 再来週",
}
_ROLES = ("user", "assistant", "user")


def _check_overlap(groups):
    """Reject ≥ 0.8 Sørensen–Dice overlap of distinct character 4-grams across splits."""
    index = defaultdict(list)
    sizes = {}
    seen = set()
    for cases in groups.values():
        pending = []
        for case in cases:
            text = "\n".join(m["content"] for m in case["messages"])
            if text in seen or case["case_id"] in sizes:
                raise ValueError("duplicate ordinary prefix")
            seen.add(text)
            grams = {text[i : i + 4] for i in range(len(text) - 3)}
            overlaps = Counter(other for gram in grams for other in index.get(gram, ()))
            if any(5 * n >= 2 * (len(grams) + sizes[key]) for key, n in overlaps.items()):
                raise ValueError("near duplicate across ordinary splits")
            sizes[case["case_id"]] = len(grams)
            pending.append((case["case_id"], grams))
        for key, grams in pending:
            for gram in grams:
                index[gram].append(key)


def ordinary(profile: str, seed: int) -> dict[str, list[dict]]:
    """Create independent role-tagged prefixes with no answer keys or continuations."""
    if profile not in ("pilot", "smoke"):
        raise ValueError(f"unknown ordinary profile: {profile}")
    counts = json.loads(Path(__file__).with_name("contract.json").read_text())["profiles"][profile]
    rng = random.Random(seed)
    groups = {}
    for split, scenarios in _SCENARIOS.items():
        forms = _FORMS[split]
        dates = _DATES[split].split()
        cases = groups[split] = []
        for action, vocabulary in scenarios:
            words = vocabulary.split()
            rng.shuffle(words)
            if profile == "smoke":
                # Six distinct nouns and dates, three prompts of each chat shape.
                single = forms[: len(forms) // 2]
                multi = forms[len(forms) // 2 :]
                rng.shuffle(dates)
                start = rng.randrange(len(single))
                plans = [
                    (word, bank[(start + i // 2) % len(bank)], dates[i])
                    for i, (word, bank) in enumerate(zip(words, [single, multi] * 3))
                ]
            else:
                plans = [
                    (word, form, day)
                    for word in words
                    for form in forms
                    for day in rng.sample(dates, 4)
                ]
            for word, form, day in plans:
                text = form.format(date=day, event=action.format(word))
                key = hashlib.sha256(("ordinary\n" + text).encode()).hexdigest()[:24]
                messages = [
                    {"role": _ROLES[i], "content": line} for i, line in enumerate(text.splitlines())
                ]
                cases.append({"case_id": key, "messages": messages})
        if len(cases) != counts[split]:
            raise ValueError(f"unexpected ordinary sample size for {split}")
        cases.sort(key=lambda row: row["case_id"])
    _check_overlap(groups)
    return groups
