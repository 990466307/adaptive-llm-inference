"""Guard the prefix boundary and the single-question / batch scoring contract."""

import unittest
from dataclasses import replace

import numpy as np

from baselines.stopping import Rule, beta_confidence, experiment_rules
from data.loader import demo_question
from evaluation.benchmark import replay
from evaluation.evaluate import evaluate, policy_stop
from features.state import FEATURE_NAMES, get_state, majority_vote
from rl.policy import Action


class StoppingTests(unittest.TestCase):
    def test_future_and_labels_are_unobservable(self):
        q = replace(demo_question(), truncated=np.array([False, True, False, False]))
        changed = replace(q, correct=~q.correct, ids=q.ids.copy(), x=q.x.copy(),
                          valid=q.valid.copy(), truncated=q.truncated.copy(),
                          tokens=q.tokens.copy(), sim_text=q.sim_text.copy(),
                          sim_hidden=q.sim_hidden.copy())
        changed.ids[3] = 0
        changed.valid[3] = False
        changed.tokens[3] = 5000
        changed.x[3] = 12
        changed.truncated[3] = True
        for matrix in (changed.sim_text, changed.sim_hidden):
            matrix[:, 3] = matrix[3, :] = 0.99
        for profile, names in FEATURE_NAMES.items():
            state = get_state(q, 3, profile=profile)
            self.assertEqual(len(state), len(names))
            np.testing.assert_array_equal(state, get_state(changed, 3, profile=profile))
        self.assertEqual(len(get_state(q, 3)), 5)
        self.assertEqual(len(get_state(q, 3, False)), 4)
        self.assertAlmostEqual(get_state(q, 3, profile="full")[-1], 1/3)
        self.assertAlmostEqual(get_state(q, 4, profile="full")[-2], 0.4)

    def test_stopping_criteria(self):
        q = replace(demo_question(), ids=np.array([0, 0, 1, 0]), valid=np.ones(4, bool))
        self.assertAlmostEqual(beta_confidence(2, 0), 0.875)
        self.assertAlmostEqual(beta_confidence(3, 3), 0.5)
        self.assertEqual(Rule("AC", .95)(q), 4)
        self.assertEqual(Rule("First-to-K", 2)(q), 2)
        self.assertEqual(Rule("Margin", 2)(q), 2)
        self.assertEqual(Rule("Entropy", 0)(q), 2)
        self.assertEqual(Rule("Check-4", 3)(q), 4)

    def test_batch_matches_online_with_invalid_answers_and_ties(self):
        q = demo_question()
        self.assertEqual(majority_vote(q, 3), 0)
        empty = replace(q, valid=np.zeros(4, bool))
        self.assertEqual(majority_vote(empty, 4), -1)
        questions = [q, empty, replace(q, ids=np.array([1, -1, 0, 0]))]
        rules = [r for r in experiment_rules() if r.method != "SC" or r.threshold <= 4]
        for rule, batch in zip(rules, replay(questions, rules)):
            online = evaluate(questions, rule)
            self.assertEqual(batch["accuracy"], online["accuracy"])
            self.assertEqual(batch["mean_tokens"], online["tokens"])
            self.assertEqual(batch["mean_samples"], online["samples"])

    def test_policy_gets_requested_state(self):
        class Agent:
            def select_action(self, state):
                return Action.STOP if state[0] >= 0.75 else Action.CONTINUE

        q = replace(demo_question(), truncated=np.zeros(4, bool))
        for profile in FEATURE_NAMES:
            self.assertEqual(policy_stop(q, Agent(), profile=profile), 3)
        with self.assertRaises(ValueError):
            get_state(demo_question(), 1, profile="full")
