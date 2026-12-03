"""Model-only resolution of an existing failed IQ with exhausted call budget."""
from .local_lab import LocalLabAgent


def require_terminal_label(label):
    if (label.get('calibration_success') is not False or label.get('calibrated_parameters') != {}
            or label.get('next_action') != 'escalate_human'
            or label.get('next_experiment') != 'ESCALATE_HARDWARE_REVIEW'
            or label.get('next_experiment_parameters') != {}):
        raise ValueError('This saved terminal intent permits only failure, no updates, and escalation; hardware disabled')


class SavedTerminalAgent(LocalLabAgent):
    def run(self, tool, scan=None):
        raise ValueError('Hardware acquisition disabled in saved terminal decision intent')

    def prepare(self, tool, scan=None):
        raise ValueError('Hardware preparation disabled in saved terminal decision intent')

    def context(self):
        result = super().context()
        result['saved_terminal_execution_intent'] = dict(hardware_acquisition_enabled=False,
            reason='Current failed initial IQ is complete and its declared 12-call budget is exhausted; no new candidate or branch may be measured',
            allowed_next_action='escalate_human', allowed_next_experiment='ESCALATE_HARDWARE_REVIEW',
            parameter_updates_allowed=False, calibration_success_allowed=False,
            original_labels_and_failed_observations_preserved=True)
        return result

    def validate(self, label, *, source='model'):
        require_terminal_label(label)
        return super().validate(label, source=source)
