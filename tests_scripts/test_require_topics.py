import json

import pytest

from thelpy_api import service
from thelpy_topics.aggregate import aggregate_topics


def part(main, words, secondary=None):
    secondary = secondary or []
    return {"part": 0, "words": words, "start": 0.0, "end": 5.0, "main": main, "main_sub": "",
            "secondary": secondary, "secondary_subs": [""] * len(secondary), "process": "", "source": "text"}


def write(tmp_path, turns):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"session_id": "S1", "turns": turns}), encoding="utf-8")
    return path


def test_session_with_topics_passes(tmp_path):
    path = write(tmp_path, [{"text": "a", "topics": [part("social", 10)]}])
    assert service.require_topics([path]) == [path]


def test_session_without_topics_is_rejected(tmp_path):
    path = write(tmp_path, [{"text": "a"}])
    with pytest.raises(ValueError):
        service.require_topics([path])


def test_chunk_takes_the_topic_with_most_words():
    chunk = aggregate_topics([[part("social", 30)], [part("substances", 10)]])
    assert chunk["topic_main"] == "social"
