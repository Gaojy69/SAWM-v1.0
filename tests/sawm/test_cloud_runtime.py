import torch
from navsim.planning.training.agent_lightning_module import AgentLightningModule


def test_validation_score_error_is_per_scene(monkeypatch):
    class Agent(torch.nn.Module):
        def name(self):
            return 'sawm_jepa_perception_based_agent'

        def forward(self, features):
            return dict(trajectory=torch.zeros(2, 8, 3), pdm_score=torch.tensor([[.9, .1], [.1, .05]]))

        def compute_score(self, targets, proposals):
            actual = torch.tensor([[.8], [.2]])
            return actual.mean(), actual.mean(), actual, torch.tensor(0.), torch.zeros(2, 9)

    module = AgentLightningModule(Agent())
    logged = {}
    monkeypatch.setattr(module, 'log', lambda key, value, **kwargs: logged.update({key: value}))
    module.validation_step(({}, {}), 0)
    torch.testing.assert_close(logged['val/score_error'], torch.tensor(.1))
