import argparse             #to read commands
import logging              #to print status of messages
import uuid                 #to pick a unique ids

from src import memory as mem           #to get long term memory functions
from src.agent import ask, build_agent          #to create chatbot , we can use build agent and ask to send a question
from src.config import get_settings             #to read setting .env - common for all the files imp


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with Campus Buddy")
    parser.add_argument("--user", default="cli-user", help="User id (long-term memory is per user)")
    parser.add_argument(
        "--session", default=None, help="Conversation id (same id = same chat history). Default: new session"
    )
    parser.add_argument("--quiet", action="store_true", help="Hide tool calls")
    args = parser.parse_args()
    session = args.session or uuid.uuid4().hex[:8]

#"math" or "3f2a9c1e"   →  "math"       # you gave one / neenga kudutheenga
#None   or "3f2a9c1e"   →  "3f2a9c1e"   # you didn't / kudukkala → random

    logging.basicConfig(level=get_settings().log_level.upper())
    agent = build_agent()                   # to getting build a bot: llm + tools + prompts + chat history or memory
    print(f"Campus Buddy ready (user '{args.user}', session '{session}'). Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()       # strip used for proper sentence space and correct sentence
        except (EOFError, KeyboardInterrupt):       # while typing incompletely or exited by keeping draft msg , can close or exit the chatbot  
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        if question == "/memories":
            items = mem.list_memories(agent.store, args.user)
            print("\n".join(f"  [{i.key}] {i.value['text']}" for i in items) or "  (no memories)")
            continue
        if question.startswith("/forget-all"):
            print(f"  deleted {mem.clear_memories(agent.store, args.user)} memories")
            continue
        if question.startswith("/forget "):
            ok = mem.delete_memory(agent.store, args.user, question.split(maxsplit=1)[1])
            print("  deleted" if ok else "  no such memory")
            continue

        reply = ask(agent, question, session, args.user)
        if not args.quiet:
            for step in reply.steps:
                print(f"  🔧 {step.tool}({step.args})")
                preview = " ".join((step.output or "").split())[:120]
                print(f"  👀 {preview}...")
        print(f"\nBot: {reply.answer}\n")


if __name__ == "__main__":
    main()

