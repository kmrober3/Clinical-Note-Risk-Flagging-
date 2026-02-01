"""PyTorch ClinicalBERT + feedforward classifier for binary risk prediction."""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class ClinicalBERTClassifier(nn.Module):
    """Clinical Note → BERT Encoder → Dense Layer → Risk Score (logit)."""

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        num_labels: int = 1,
        dropout: float = 0.1,
        freeze_bert_layers: int = 0,
    ):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        if freeze_bert_layers > 0:
            for layer in self.bert.encoder.layer[:freeze_bert_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = outputs.pooler_output
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled).squeeze(-1)
        return logits

    @classmethod
    def tokenizer_from_pretrained(cls, model_name: str):
        return AutoTokenizer.from_pretrained(model_name)


def get_bert_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)
