"""DSV41F soft thinking budget, independent of tokenizer and device.

The prompt determines phase, never count. Preview observes speculative prefixes
on a copy; only emitted tokens update the request state. 0/None disables bias.
"""
from dataclasses import dataclass, replace

MAX_BIAS = 32.0


def validate_budget(value):
    if value is None:
        return 0
    if type(value) is not int or not 0 <= value <= 2147483647:
        raise ValueError('thinking_budget_tokens must be a non-negative int32')
    return value


def end_bias(count, budget):
    if budget <= 0 or 10 * count <= 9 * budget:
        return 0.0
    x = min(1.0, max(0.0, (10 * count - 9 * budget) / budget))
    return MAX_BIAS * x * x


@dataclass
class ThinkingBudget:
    budget: int
    start_id: int
    end_id: int
    assistant_id: int
    active: bool = False
    count: int = 0
    closed: bool = False

    @classmethod
    def from_prompt(cls, budget, prompt, *, start_id, end_id, assistant_id):
        state = cls(validate_budget(budget), start_id, end_id, assistant_id)
        if not state.budget:
            return state
        start = next((i for i in range(len(prompt)-1, -1, -1)
                      if int(prompt[i]) == assistant_id), -1)
        if start >= 0:
            state.accept(prompt[start+1:])
            state.count = 0
        return state

    def observe(self, token):
        if not self.budget or self.closed:
            return
        token = int(token)
        if token == self.end_id:
            self.active, self.closed = False, True
        elif token == self.start_id:
            self.active = True
        elif self.active:
            self.count += 1

    def accept(self, tokens):
        for token in tokens:
            self.observe(token)

    def preview(self, proposals):
        """Input[0] is an already-observed anchor; row j predicts j+1."""
        state, result = replace(self), []
        for j, token in enumerate(proposals):
            if j:
                state.observe(token)
            result.append(end_bias(state.count, state.budget) if state.active else 0.0)
        return result
