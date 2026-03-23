from data.create_calibration_dataset import createCalDataset

from transformers import MambaConfig, MambaForCausalLM

import os
import torch
from torch.utils.data import DataLoader


quant_bit = 8

def quantize_model(model, bits):
    scales = {}
    #named parameters is more efficient for weight iteration, and naturally support access
    #to only learnable parameters (nn.Parameter objects), compared to using .state_dict()
    for name, param in model.named_parameters():
        
        # I only want to quantize weights of linear and conv layers
        if "weight" in name and "norm" not in name:
            W = param.data
            # Quantize the weight
            w_val = torch.max(torch.abs(W))
            denominator = 2**(bits - 1) - 1 #quant_bit -1 due to signed ints
            scale = w_val/denominator

            if scale == 0.0: #prevent W/0
                scale = 1.0
            W_q = torch.round(W/scale)
            W_scaled = W_q * scale # Fake quant setup

            param.data.copy_(W_scaled)
            scales[name] = scale

    return scales

def evaluate_model(model, dataset, device="cuda"):
    model.to(device)
    model.eval()

    total_loss = 0
    total_steps = 0

    dataloader = DataLoader(dataset, batch_size=4)

    with torch.no_grad():
        for batch in dataloader:

            #for CausalLM labels are the inputs_ids shifted
            input_ids = torch.stack(batch["input_ids"]).to(device)
            labels = input_ids.clone()

            #hugging face automatically handles the shifting to get the next input (label)
            outputs = model(input_ids, labels=labels) 
            loss = outputs.loss #model return loss item together with outputs

            total_loss += loss
            total_steps += 1

            if total_steps % 10 == 0: #loggin info
                print(f"Step {total_steps}/{len(dataloader)} | Loss: {loss.item():.4f}")

    avg_loss = total_loss / total_steps
    perplexity = torch.exp(torch.tensor(avg_loss))

    return avg_loss, perplexity.item()

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_model = MambaForCausalLM.from_pretrained("state-spaces/mamba-130m-hf") # Teacher model
    cal_ds = createCalDataset()
    bits = 8
    scales = quantize_model(teacher_model, bits)

    avg_loss, perplexity = evaluate_model(teacher_model, cal_ds, device=device)

    print(f"Average Loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.4f}")
