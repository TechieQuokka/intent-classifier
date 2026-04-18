"""
main.py
Intent Classifier CLI
"""

from classifier import IntentClassifier

THRESHOLD = 0.60
BAR_WIDTH  = 30


def render_bar(score: float) -> str:
    filled = int(score * BAR_WIDTH)
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def render_tag(score: float, rank: int) -> str:
    if rank == 0:
        return "🥇"
    if score >= THRESHOLD:
        return "🟢"
    if score >= 0.40:
        return "🟡"
    return "🔴"


def print_results(query: str, results: list[dict]):
    print(f"\n{'─' * 60}")
    print(f"  입력: \"{query}\"")
    print(f"{'─' * 60}")
    print(f"  {'#':<3} {'태그':<4} {'유사도':<8} {'바':<{BAR_WIDTH+2}} 의도")
    print(f"  {'─'*3} {'─'*4} {'─'*7} {'─'*BAR_WIDTH} {'─'*15}")

    for i, r in enumerate(results):
        tag  = render_tag(r["score"], i)
        bar  = render_bar(r["score"])
        print(f"  #{i+1:<2} {tag}  {r['score']:.4f}  {bar}  {r['intent']}  ({r['description']})")

    top = results[0]
    print(f"\n  → ", end="")
    if top["score"] >= THRESHOLD:
        print(f"✅ 분류 성공: [{top['intent']}]  (score={top['score']:.4f})")
    else:
        print(f"❓ 분류 실패: 임계값({THRESHOLD}) 미달  (최고 score={top['score']:.4f})")
    print()


def main():
    print("=" * 60)
    print("  🧠 Intent Classifier  —  Qwen3-Embedding-8B-Q8_0")
    print("=" * 60)

    clf = IntentClassifier()

    print("💬 문장을 입력하세요. 종료: 'q' 또는 Ctrl+C\n")

    while True:
        try:
            query = input("  > ").strip()
            if not query:
                continue
            if query.lower() in ("q", "quit", "exit"):
                print("\n👋 종료합니다.")
                break

            results = clf.classify(query)
            print_results(query, results)

        except KeyboardInterrupt:
            print("\n\n👋 종료합니다.")
            break


if __name__ == "__main__":
    main()
