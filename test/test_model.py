import safetensors.torch

path = "/b3-mix03/sppro/permanent/lingao/vla/openpi05/checkpoints/ftp1_v0426_50kstep/ftp1_pretrain_v0426_50kstep/model.safetensors"
sd = safetensors.torch.load_file(path)

for k in sd:
    if "embed_tokens.weight" in k:
        print(k, sd[k].shape)