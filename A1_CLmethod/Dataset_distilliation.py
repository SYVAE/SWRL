import torch
import torch.nn as nn
import torch.nn.functional as F














def dist(x, y, method='mse'):
    """Distance objectives
    """
    if method == 'mse':
        dist_ = (x - y).pow(2).sum()
    elif method == 'l1':
        dist_ = (x - y).abs().sum()
    elif method == 'l1_mean':
        n_b = x.shape[0]
        dist_ = (x - y).abs().reshape(n_b, -1).mean(-1).sum()
    elif method == 'cos':
        x = x.reshape(x.shape[0], -1)
        y = y.reshape(y.shape[0], -1)
        dist_ = torch.sum(1 - torch.sum(x * y, dim=-1) /
                          (torch.norm(x, dim=-1) * torch.norm(y, dim=-1) + 1e-6))

    return dist_

def add_loss(loss_sum, loss):
    if loss_sum == None:
        return loss
    else:
        return loss_sum + loss

def cross_entropy( preds, targets, tasks):
    # The inputs and targets could come from single task or a mix of tasks
    # The network always makes the predictions with all its heads
    # The criterion will match the head and task to calculate the loss

    loss = 0
    lenght=0
    for t, t_preds in preds.items():
        # The index of inputs that matched specific task
        inds = [i for i in range(len(tasks)) if tasks[i] == t]
        if len(inds) > 0:
            t_preds = t_preds[inds]
            t_target = targets[inds]
            # restore the loss from average
            loss += F.cross_entropy(t_preds, t_target) * len(inds)
            lenght+=len(inds)
    # Average the total loss by the mini-batch size
    loss /= lenght

    return loss

def matchloss(img_real, img_syn, lab_real, lab_syn, model,task):
    """Matching losses (feature or gradient)
    """
    loss = None
    # criterion = nn.CrossEntropyLoss()
    output_real = model(img_real)
    loss_real = torch.nn.functional.cross_entropy(output_real[task], lab_real)
    g_real = torch.autograd.grad(loss_real, model.parameters(),allow_unused=True)
    g_reallist=[]
    for g in g_real:
        if g is not None:
            g_reallist.append(g.detach())
        else:
            g_reallist.append(None)

    output_syn = model(img_syn)
    loss_syn = torch.nn.functional.cross_entropy(output_syn[task], lab_syn)
    g_syn = torch.autograd.grad(loss_syn, model.parameters(), create_graph=True,allow_unused=True)

    for i in range(len(g_reallist)):
        if g_real[i] is not None:
            if (len(g_real[i].shape) == 1):  # bias, normliazation
                continue
            if (len(g_real[i].shape) == 2):
                continue
        if g_real[i] is not None:
            loss = add_loss(loss, dist(g_reallist[i], g_syn[i]))
    loss=loss/len(g_reallist)
    loss+=(torch.nn.functional.huber_loss(output_real[task].detach(),output_syn[task]))
    return loss
