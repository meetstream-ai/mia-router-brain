"""Preflight one final response against the pinned Adapter's speech queue."""

import re

SENTENCE_END = re.compile(r"[.!?](?:\s|$)")
CHUNK_LIMIT = 120
QUEUE_CAPACITY = 8


def fits_speech_queue(text: str) -> bool:
    # Match MeetingOutput.event's chunk boundaries, including its completion
    # flush. The entire result must fit before any of it is emitted.
    for _ in range(QUEUE_CAPACITY):
        if not text.strip():
            return True
        sentence = SENTENCE_END.search(text)
        if sentence and sentence.end() <= CHUNK_LIMIT:
            end = sentence.end()
        elif len(text) >= CHUNK_LIMIT:
            boundary = max(
                text.rfind(" ", 0, CHUNK_LIMIT), text.rfind(",", 0, CHUNK_LIMIT)
            )
            end = boundary + 1 if boundary > 0 else CHUNK_LIMIT
        else:
            return True
        text = text[end:]
    return not text.strip()
