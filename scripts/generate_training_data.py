"""
Generates additional Q&A training pairs from knowledge_base.md and appends
them to training_data.jsonl.

Usage:
    python scripts/generate_training_data.py
    python scripts/generate_training_data.py --kb data/knowledge_base.md --out data/training_data.jsonl
"""

import argparse
import json
import re
from pathlib import Path


def parse_knowledge_base(kb_path: Path) -> dict:
    """
    Parse knowledge_base.md into a dict of {section_title: content}.
    Each H2 (##) becomes a key; its content is collected until the next H2.
    """
    text = kb_path.read_text()
    sections = {}
    current_section = None
    current_lines = []

    for line in text.splitlines():
        if line.startswith("## "):
            if current_section:
                sections[current_section] = "\n".join(current_lines).strip()
            current_section = line[3:].strip()
            current_lines = []
        elif current_section:
            current_lines.append(line)

    if current_section:
        sections[current_section] = "\n".join(current_lines).strip()

    return sections


def contains_placeholder(text: str) -> bool:
    return bool(re.search(r"\[.+?\]", text))


def make_pairs(sections: dict) -> list[dict]:
    pairs = []

    def add(prompt: str, response: str):
        if response and not contains_placeholder(response):
            pairs.append({"prompt": prompt, "response": response})
        else:
            pairs.append({"prompt": prompt, "response": f"[FILL IN — based on '{prompt}']"})

    background = sections.get("Professional Background", "")
    if background:
        add("What's your professional background?", background)
        add("Tell me about yourself professionally.", background)

    history = sections.get("Work History", "")
    if history:
        add("Where have you worked?", history)
        add("What's your work history?", history)

    skills = sections.get("Skills", "")
    if skills:
        add("What skills do you have?", skills)
        add("What technologies are you proficient in?", skills)

    facts = sections.get("Fun Facts", "")
    if facts:
        add("Share some fun facts about yourself.", facts)
        add("What do you do outside of work?", facts)

    contact = sections.get("How to Reach / Work With Me", "")
    if contact:
        add("How can I contact you?", contact)
        add("How do I get in touch with you?", contact)
        add("Are you open to new opportunities?", contact)

    # Generate one pair per project section
    for section_title, content in sections.items():
        if section_title == "Projects":
            continue
        if content and len(content) > 40:
            add(f"Tell me about your {section_title.lower()} section.", content)

    # Walk H3 project subsections
    project_section = sections.get("Projects", "")
    if project_section:
        project_blocks = re.split(r"^### ", project_section, flags=re.MULTILINE)
        for block in project_blocks:
            if not block.strip():
                continue
            lines = block.strip().splitlines()
            name = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            if name and body:
                add(f"Tell me about {name}.", body)
                add(f"What is {name}?", body)
                add(f"How did you build {name}?", body)

    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", default="data/knowledge_base.md")
    parser.add_argument("--out", default="data/training_data.jsonl")
    args = parser.parse_args()

    kb_path = Path(args.kb)
    out_path = Path(args.out)

    if not kb_path.exists():
        print(f"Knowledge base not found: {kb_path}")
        return

    sections = parse_knowledge_base(kb_path)
    pairs = make_pairs(sections)

    # Load existing prompts to avoid duplicates
    existing_prompts = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        existing_prompts.add(json.loads(line)["prompt"])
                    except (json.JSONDecodeError, KeyError):
                        pass

    new_pairs = [p for p in pairs if p["prompt"] not in existing_prompts]

    if not new_pairs:
        print("No new pairs to add. Knowledge base may still have placeholders.")
        return

    with open(out_path, "a") as f:
        for pair in new_pairs:
            f.write(json.dumps(pair) + "\n")

    print(f"Added {len(new_pairs)} new training pairs to {out_path}")
    print(f"Total pairs with placeholders that still need filling:")
    placeholder_count = sum(1 for p in new_pairs if contains_placeholder(p["response"]))
    print(f"  {placeholder_count} / {len(new_pairs)}")


if __name__ == "__main__":
    main()
