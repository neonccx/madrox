MINIMUM_SUCCESS_ATTEMPTS = 10


def target_execution_status(status):
    attempts = status.get('attempts', 0)
    passed = bool(status.get('workflow', {}).get('workflow_executed')) and attempts >= MINIMUM_SUCCESS_ATTEMPTS
    return ('workflow_executed' if passed else 'needs_review', attempts)
