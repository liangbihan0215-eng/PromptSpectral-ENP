"""WGAN-GP generator from the archived PI nickel experiments."""

import numpy as np


def generate_wgan(values, count, seed, steps=150, device='cpu'):
    """仅学习本次训练折失败记录的数值；返回有限范围内的模拟值。"""
    import torch
    from torch import nn
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('指定 WGAN CUDA，但 CUDA 不可用。')
    dev = torch.device(device)
    arr = np.asarray(values, np.float32)
    low, high = np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
    med = np.nanmedian(arr, axis=0)
    width = np.where(high > low, high-low, 1.)
    scaled = np.clip((np.where(np.isfinite(arr), arr, med)-low)/width*2-1, -1, 1)
    # CPU 和 CUDA 的随机状态都在上下文中恢复，不影响其他候选模型。
    devices = [torch.cuda.current_device()] if device == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device == 'cuda': torch.cuda.manual_seed_all(seed)
        data = torch.tensor(scaled, device=dev, dtype=torch.float32)
        dim = data.shape[1]
        gen = nn.Sequential(nn.Linear(8, 32), nn.LeakyReLU(.2), nn.Linear(32, 32),
                            nn.LeakyReLU(.2), nn.Linear(32, dim), nn.Tanh()).to(dev)
        critic = nn.Sequential(nn.Linear(dim, 32), nn.LeakyReLU(.2),
                               nn.Linear(32, 32), nn.LeakyReLU(.2), nn.Linear(32, 1)).to(dev)
        og = torch.optim.Adam(gen.parameters(), lr=.0001, betas=(.5,.9))
        od = torch.optim.Adam(critic.parameters(), lr=.0001, betas=(.5,.9))
        batch = min(32, len(data))
        for _ in range(steps):
            for _ in range(3):
                real = data[torch.randint(len(data), (batch,), device=dev)]
                fake = gen(torch.randn(batch, 8, device=dev)).detach()
                alpha = torch.rand(batch, 1, device=dev)
                interp = (alpha*real + (1-alpha)*fake).requires_grad_(True)
                grad = torch.autograd.grad(critic(interp).sum(), interp, create_graph=True)[0]
                loss_d = critic(fake).mean()-critic(real).mean()+10*((grad.norm(2,dim=1)-1)**2).mean()
                od.zero_grad(); loss_d.backward(); od.step()
            loss_g = -critic(gen(torch.randn(batch,8,device=dev))).mean()
            og.zero_grad(); loss_g.backward(); og.step()
            if not torch.isfinite(loss_d) or not torch.isfinite(loss_g):
                raise RuntimeError('WGAN-GP 损失非有限值；实验终止，请检查数据。')
        with torch.no_grad():
            out = gen(torch.randn(count, 8, device=dev)).cpu().numpy()
    return np.clip(low+(out+1)*.5*width, low, high)
