import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AdamW


def distillation_loss(student_logits, teacher_logits, labels, temperature=2.0, alpha=0.5):
    """
    Standard Distillation Loss: Alpha * KL_Div + (1 - Alpha) * CrossEntropy
    """
    # 1. Soft targets (KL Divergence)
    # We apply temperature scaling to smooth the probability distributions
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction='batchmean'
    ) * (temperature ** 2)

    # 2. Hard targets (Standard Cross Entropy with ground truth)
    hard_loss = F.cross_entropy(
        student_logits.view(-1, student_logits.size(-1)), labels.view(-1))

    return alpha * soft_loss + (1 - alpha) * hard_loss


# 1. Load Models
teacher_id = "google/medgemma-7b"  # Example teacher
student_id = "google/gemma-2b"   # Example student

tokenizer = AutoTokenizer.from_pretrained(teacher_id)
teacher_model = AutoModelForCausalLM.from_pretrained(
    teacher_id, torch_dtype=torch.float16, device_map="auto")
student_model = AutoModelForCausalLM.from_pretrained(
    student_id, torch_dtype=torch.float16, device_map="auto")

# Teacher stays in eval mode (frozen)
teacher_model.eval()
student_model.train()

optimizer = AdamW(student_model.parameters(), lr=5e-5)

# 2. Training Loop (Simplified)


def train_step(input_ids, attention_mask, labels):
    optimizer.zero_grad()

    # Get Teacher Logits (No gradient needed)
    with torch.no_grad():
        teacher_outputs = teacher_model(
            input_ids=input_ids, attention_mask=attention_mask)
        teacher_logits = teacher_outputs.logits

    # Get Student Logits
    student_outputs = student_model(
        input_ids=input_ids, attention_mask=attention_mask)
    student_logits = student_outputs.logits

    # Calculate Loss
    loss = distillation_loss(student_logits, teacher_logits, labels)

    loss.backward()
    optimizer.step()

    return loss.item()

# Example usage with dummy data
# inputs = tokenizer("Patient presents with acute chest pain...", return_tensors="pt").to("cuda")
# loss = train_step(inputs['input_ids'], inputs['attention_mask'], inputs['input_ids'])
