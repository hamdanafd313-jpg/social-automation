"""List connected Buffer channels (name, service, ID) without printing secrets."""

from __future__ import annotations

from dotenv import load_dotenv

from core.buffer_client import BufferClient


def main() -> None:
    load_dotenv()
    client = BufferClient()
    channels = client.list_channels()
    if not channels:
        print("No channels found. Connect YouTube and Facebook in Buffer first.")
        return

    print("Connected Buffer channels:")
    for ch in channels:
        print(f"  - {ch.get('name', 'Unnamed')} ({ch.get('service', 'unknown')}): {ch.get('id', '')}")


if __name__ == "__main__":
    main()
