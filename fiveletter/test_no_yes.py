"""The split loop's two answers to "no word that passed the referee got a yes".

"play" plays the first word that passed. "ask-again" tells the Proposer those
words were tried, asks it again while calls remain, and plays one of them only
as a last resort.

    python -I -m unittest discover -s fiveletter -p "test_no_yes.py"
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import game  # noqa: E402
import team  # noqa: E402

BOARD = [("lunar", "10000"), ("olive", "12002")]  # the secret word was globe
REAL = {"globe", "slope", "close"}                # what the stand-in word check knows


class Scripted(team.Backend):
    """Stand-in Models. The Proposer says its scripted answers in turn (the last
    one again after that). The referee marks by the real rule; the word check
    says yes to the words in REAL. Playing code never sees those rules."""

    def __init__(self, proposals):
        super().__init__()
        self.proposals = list(proposals)
        self.asked = []

    def calls(self, task, fmt, text, temperature, seeds):
        if task == "proposer":
            self.asked.append(text)
            answer = self.proposals[min(len(self.asked), len(self.proposals)) - 1]
        elif task == "referee":
            guess, word = game.parse_referee(text)
            answer = game.referee_answer(guess, word)
        elif task == "wordcheck":
            answer = "yes" if game.parse_wordcheck(text) in REAL else "no"
        else:
            raise AssertionError(task)
        self.record(task, fmt, text, answer, seconds=0.0, tokens_in=0, tokens_out=0)
        return [answer for _ in seeds]


def play(proposals, **options):
    backend = Scripted(proposals)
    record = team.play_split_move(BOARD, backend, "reader+proposer+referee+wordcheck",
                                  {"wordcheck": "plain"}, gold_notes=True, **options)
    return record, backend


class NoYes(unittest.TestCase):
    def test_the_example_words(self):
        # blode is made up, fits the board and is not a word; globe fits and is one.
        self.assertTrue(game.fits("blode", BOARD))
        self.assertTrue(game.fits("globe", BOARD))
        self.assertNotIn("blode", REAL)

    def test_play_plays_the_first_word_that_passed(self):
        record, backend = play(["blode", "globe"])
        self.assertEqual(record["move"], "blode")
        self.assertEqual(record["proposer_calls_used"], 1)
        self.assertFalse(record["fallback"])
        self.assertNotIn("last_resort", record)
        self.assertEqual(record["checks"][0]["wordcheck"], "no")

    def test_play_is_the_default(self):
        self.assertEqual(play(["blode", "globe"])[0], play(["blode", "globe"], no_yes="play")[0])

    def test_ask_again_asks_the_proposer_again(self):
        record, backend = play(["blode", "globe"], no_yes="ask-again")
        self.assertEqual(record["move"], "globe")
        self.assertEqual(record["proposer_calls_used"], 2)
        self.assertFalse(record["fallback"])
        self.assertFalse(record["last_resort"])
        self.assertTrue(backend.asked[0].endswith("| tried -"))
        self.assertTrue(backend.asked[1].endswith("| tried blode"))   # the held word is told as tried
        self.assertEqual([c["wordcheck"] for c in record["checks"]], ["no", "yes"])

    def test_ask_again_keeps_the_held_word_as_a_last_resort(self):
        record, backend = play(["blode"], no_yes="ask-again", retries=5)
        self.assertEqual(record["move"], "blode")
        self.assertTrue(record["last_resort"])
        self.assertFalse(record["fallback"])
        self.assertEqual(record["chosen"], 0)
        self.assertLessEqual(record["proposer_calls_used"], 6)
        self.assertGreater(record["proposer_calls_used"], 1)

    def test_ask_again_with_a_yes_at_once_changes_nothing(self):
        a, _ = play(["globe"], no_yes="ask-again")
        b, _ = play(["globe"])
        self.assertEqual(a["move"], b["move"])
        self.assertEqual(a["proposer_calls_used"], 1)
        self.assertFalse(a["last_resort"])

    def test_ask_again_still_falls_back_when_nothing_passes(self):
        record, _ = play(["whole"], no_yes="ask-again", retries=2, repairs=0)
        self.assertTrue(record["fallback"])
        self.assertFalse(record["last_resort"])
        self.assertEqual(record["move"], "whole")

    def test_a_list_with_a_held_word_then_a_yes_plays_the_yes(self):
        record, _ = play(["blode globe"], no_yes="ask-again")
        self.assertEqual(record["move"], "globe")
        self.assertEqual(record["proposer_calls_used"], 1)

    def test_bad_option_is_refused(self):
        with self.assertRaises(ValueError):
            play(["globe"], no_yes="veto")


if __name__ == "__main__":
    unittest.main()
