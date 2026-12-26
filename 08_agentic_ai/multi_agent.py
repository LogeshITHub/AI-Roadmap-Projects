"""Project 08 (Part 3) - Multi-Agent Team: Researcher -> Writer -> Critic
=====================================================================
Covers:
  - role specialization (each agent has one job)
  - shared state passing (notes -> draft -> review)
  - critic + revision loop (feedback improves the draft)
  - saving the final artifact

Offline (no API key needed): agents use the local knowledge base.
Run: python multi_agent.py
"""

from pathlib import Path

from tools import search_knowledge

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


class ResearcherAgent:
    """Collects facts about the topic from the knowledge base."""

    name = "Researcher"

    def run(self, topic: str) -> str:
        queries = [topic, f"{topic} tools planning", f"{topic} challenges memory"]
        notes = []
        for q in queries:
            result = search_knowledge(q)
            if "No matching knowledge" not in result:
                notes.append(result)
        # remove duplicate lines while keeping order
        seen, unique = set(), []
        for block in notes:
            for line in block.splitlines():
                if line not in seen:
                    seen.add(line)
                    unique.append(line)
        return "\n".join(unique) if unique else "No notes found in the knowledge base."


class WriterAgent:
    """Turns notes into a structured markdown draft."""

    name = "Writer"

    def draft(self, topic: str, notes: str) -> str:
        return (
            f"# Report: {topic}\n\n"
            f"## Key Findings\n{notes}\n"
        )

    def revise(self, topic: str, draft: str, feedback: list) -> str:
        extra = (
            "\n## Summary\n"
            f"This report explains {topic} using notes collected by the Researcher agent "
            "from the local knowledge base. The draft was reviewed by the Critic agent and "
            "improved based on the feedback below.\n\n"
            "## Review Addressed\n"
            + "\n".join(f"- {item}" for item in feedback)
            + "\n"
        )
        return draft.rstrip() + "\n" + extra


class CriticAgent:
    """Reviews the draft and decides approve / needs revision."""

    name = "Critic"

    def run(self, topic: str, draft: str) -> dict:
        words = len(draft.split())
        feedback = []
        if "## Key Findings" not in draft:
            feedback.append("Add a Key Findings section.")
        if "## Summary" not in draft:
            feedback.append("Add a Summary section that explains the topic briefly.")
        if words < 60:
            feedback.append("The report is too short; add more detail.")
        approved = len(feedback) == 0
        if approved:
            feedback.append("Report is complete and well-structured.")
        return {"approved": approved, "word_count": words, "feedback": feedback}


def run_team(topic: str, max_revisions: int = 2):
    researcher, writer, critic = ResearcherAgent(), WriterAgent(), CriticAgent()
    transcript = []

    print("=" * 66)
    print(f"MULTI-AGENT RUN | topic: {topic}")
    print("=" * 66)

    # Round 1: research
    notes = researcher.run(topic)
    transcript.append(("Researcher", "Collected notes", notes))
    print(f"\n[{researcher.name}] collected {len(notes.splitlines())} note(s).")

    # Round 2: write draft
    draft = writer.draft(topic, notes)
    print(f"\n[{writer.name}] wrote draft v1 ({len(draft.split())} words).")

    # Round 3+: critique and revise until approved
    revision = 1
    while True:
        review = critic.run(topic, draft)
        print(f"\n[critic] approved={review['approved']} words={review['word_count']}")
        for item in review["feedback"]:
            print(f"  - {item}")
        transcript.append(("Critic", f"review of draft v{revision}", str(review)))

        if review["approved"] or revision > max_revisions:
            break

        draft = writer.revise(topic, draft, review["feedback"])
        revision += 1
        print(f"\n[{writer.name}] revised draft -> v{revision} ({len(draft.split())} words).")

    # Save final report
    OUT_DIR.mkdir(exist_ok=True)
    report_path = OUT_DIR / "report.md"
    report_path.write_text(draft.rstrip() + "\n", encoding="utf-8")

    print("\n" + "-" * 66)
    print("FINAL REPORT")
    print("-" * 66)
    print(draft)
    print("-" * 66)
    print(f"approved: {review['approved']} | revisions: {revision - 1} | saved: {report_path}")
    return draft, review


def main():
    run_team("agentic ai")
    print("\nDone. Next: Project 09 - MLOps & Deployment.")


if __name__ == "__main__":
    main()
