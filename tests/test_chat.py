from research_agent.chat import parse_command


def test_parse_command():
    assert parse_command("/save  notes ") == ("/save", "notes")
    assert parse_command("/WHY") == ("/why", "")
    assert parse_command("what is GRACE?") is None
