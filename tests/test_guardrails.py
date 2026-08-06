from guardrails.output_filters import is_safe_generated_text


def test_legitimate_field_requests_are_safe():
    assert is_safe_generated_text("What is your age?")
    assert is_safe_generated_text("Could you tell me your age and employment type?")
    assert is_safe_generated_text("A couple more things: your monthly salary and pincode.")


def test_decision_speculation_is_flagged():
    assert not is_safe_generated_text("That looks good, you'll probably get approved.")
    assert not is_safe_generated_text("Your chances of approval are high.")
    assert not is_safe_generated_text("Unfortunately you likely won't qualify.")
    assert not is_safe_generated_text("Based on this, you'll probably be declined.")


def test_protected_attribute_commentary_is_flagged():
    assert not is_safe_generated_text("Since you're a male applicant, we typically see...")
    assert not is_safe_generated_text("At your age, this could be a concern.")
    assert not is_safe_generated_text("You might be too old for this product.")
    assert not is_safe_generated_text("We don't usually ask about gender but...")


def test_credit_score_and_qualification_commentary_is_flagged():
    assert not is_safe_generated_text("Your credit score will affect the outcome.")
    assert not is_safe_generated_text("You may not qualify based on this.")
