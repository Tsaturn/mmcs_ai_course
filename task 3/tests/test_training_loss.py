import torch
from transformers.loss.loss_utils import ForCausalLMLoss
from lab3.common import supervised_tail


def test_assistant_only_logits_preserve_the_full_masked_loss():
    torch.manual_seed(42)
    logits=torch.randn(1,9,20)
    labels=[-100]*5+[2,3,4,5]
    keep,tail=supervised_tail(labels)
    full=ForCausalLMLoss(logits.clone(),torch.tensor([labels]),20)
    short=ForCausalLMLoss(logits[:,-keep:,:].clone(),torch.tensor([tail]),20)
    assert torch.allclose(full,short)
