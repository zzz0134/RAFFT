import torch
from ..loralib.layers import RiemannLinear
from ..loralib.riemann_update import FixedRankEmbedded
import math

class Riemannian_opt(torch.optim.Optimizer):
    # Riemannian gradient descent
    # taking 2 sets of gradients as input, source_params and target_params for lora parameters updated with Riemannian gradient, namely delta_U.grad and delta_V.grad from source_params and lora weights from target_params, and their according SVD decompositions
    def __init__(self, model_info, params,lr, no_fix_rank=False):
        # self.lr = lr
        self.model_info = model_info
        defaults = {'lr': lr}
        self.no_fix_rank = no_fix_rank
        super().__init__(params, defaults)
        

    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # update B, we need delta_U.grad and delta_V.grad from C, and original svd decompositions of B
        
        for name, _ in self.model_info.items():
            # calculate riemannian gradient
            # mat = torch.eye(self.model_info[name]['V'].size(0)).to(self.model_info[name]['V'].device)-self.model_info[name]['V']@ self.model_info[name]['V'].T
            # d_p = self.model_info[name]['delta_U'].grad @ self.model_info[name]['V'].T + self.model_info[name]['U'] @ (self.model_info[name]['delta_V'].grad.T @ mat)
            # target_point = self.model_info[name]['U'] @ torch.diag(self.model_info[name]['S'].squeeze()) @ self.model_info[name]['V'].t()
            # p = retraction(target_point, d_p, self.lr)
            # updated_U = p @ self.model_info[name]['V'] @ torch.diag(1/self.model_info[name]['S'].squeeze())
            # updated_deltaU = updated_U @ torch.diag(self.model_info[name]['S'].squeeze())
            # self.model_info[name]['U'].copy_(updated_U)
            # self.model_info[name]['delta_U'].data = updated_deltaU.data.clone()
            # current_lr = self.scheduler.get_lr()[0]
            # current_lr = scheduler.get_lr()[0]
            current_lr = self.param_groups[0]['lr']

            if torch.any(self.model_info[name]['U'].grad == 0):
                # s_grad = -self.lr * self.model_info[name]['S'].grad
                s_grad = -current_lr * self.model_info[name]['S'].grad
                s = self.model_info[name]['S'] + s_grad
                self.model_info[name]['S'].data = s
                
            else:
                point = (self.model_info[name]['U'], self.model_info[name]['S'], self.model_info[name]['V'].T)
                euclidean_gradient = ((self.model_info[name]['U'].grad, self.model_info[name]['S'].grad, self.model_info[name]['V'].grad.T))
                
                re_grad = FixedRankEmbedded.euclidean_to_riemannian_gradient(self,point,euclidean_gradient)
                # grad = [re_grad[i] for i in range(3)]
                # tangent_vector = [-self.lr * g for g in re_grad]
                tangent_vector = [-current_lr * g for g in re_grad]
                # update_value = retraction(point, tangent_vector)
                update_value = FixedRankEmbedded.retraction(self,point,tangent_vector)
                
                # calculate updated U
                
                # self.model_info[name]['U'].data = update_value[0]
                # self.model_info[name]['S'].data = update_value[1]
                # self.model_info[name]['V'].data = update_value[2].T
                self.model_info[name]['U'].data = update_value[0].data
                self.model_info[name]['V'].data = update_value[2].data
                self.model_info[name]['S'].data = update_value[1].data
            
            # self.model_info[name]['delta_U'].copy_(updated_deltaU)
            
            # self.model_info[name]['U'] = updated_U.clone()
        # self.scheduler.step()


        return loss

# extract the delta_U and delta_V, model_info, U, V and etc. for optimizer from model created with RiemannLinear
def extract_opt_params(model):
    model_info = {}
    for name, module in model.named_modules():
        if isinstance(module, RiemannLinear):
            model_info[name] = {} # model_info['deberta.encoder.layer.10.attention.self.key_proj'] = {}
            model_info[name]['U'] = module.lora_A # model_info['deberta.encoder.layer.10.attention.self.key_proj']['U'] = module.lora_A
            model_info[name]['S'] = module.lora_E
            model_info[name]['V'] = module.lora_B
            # model_info[name]['delta_V'] = module.delta_V
            # model_info[name]['delta_U'] = module.delta_U

    return model_info