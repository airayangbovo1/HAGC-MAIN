# Copyright 2019 Bytedance Inc. All Rights Reserved.
# Copyright 2018 Uber Technologies, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Gradient compression algorithms."""
import random
import torch
import numpy as np
import warnings
import hadamard_cuda
import time

from scipy.stats import norm


class Compressor(object):
    """Interface for compressing and decompressing a given tensor."""
    @staticmethod
    def compress(tensor, name=None, info=None):
        """Compresses a tensor and returns it with the context needed to decompress it."""
        pass

    @staticmethod
    def decompress(tensor, ctx):
        """Decompress the tensor with the given context."""
        pass

################################################################################
################################################################################

class NoneCompressor(Compressor):
    """Default no-op compression."""
    @staticmethod
    def compress(tensor, name=None, info=None):
        """Returns the tensor unmodified."""
        return tensor, None

    @staticmethod
    def decompress(tensor, ctx):
        """Returns the tensor unmodified."""
        return tensor

################################################################################
################################################################################

    def __init__(self, params):
        self.kp = params['kp']
        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.nclients = 1
        self.momentum = params.get('momentum', 0.9)
        self.gradients = {}
        self.residuals = {}
    
    def update_memory(self, tensor, name):
        # update residuals
        if name in self.residuals:
            mmt = self.residuals[name]
            mmt.mul_(self.momentum).add_(tensor)
        else:
            self.residuals[name] = tensor.detach().clone()
        # update accumulated gradient
        if name in self.gradients:
            vec = self.gradients[name]
            vec.add_(mmt)
        else:
            self.gradients[name] = tensor.detach().clone()
            vec = self.gradients[name]
        return vec
    
    def apply_mask(self, name, mask, not_mask):

        self.residuals[name].index_fill_(dim=0, index=mask, value=0)
        self.gradients[name].index_fill_(dim=0, index=mask, value=0)

    """
    This function returns a tensor of indices and values of top coordinates to send, i.e.,
    the i-th element is the index of the top i-th coordinate of the input tensor
    and the (k%*d + i)-th element if the value of the top i-th coordinate.
    """
    def compress(self, tensor, name, info=None):
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()

        orig_size = tensor.size()
        tensor = tensor.view(-1)
        d = tensor.numel()
        compressed_num = int(self.kp * d)
        if d < 0:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)
            # update residuals and gradients
            tensor = self.update_memory(tensor, name)
            
            # find top values of their indices
            sort, idx = tensor.abs().sort(descending=True)

            res[:compressed_num] = idx[:compressed_num]
            res[compressed_num : 2*compressed_num] = tensor[idx[:compressed_num]]
            mask = idx[:compressed_num]
            not_mask = idx[compressed_num:]
            
            # apply mask
            self.apply_mask(name, mask, not_mask)

        
        all_end.record()
        torch.cuda.synchronize()

        return res, {'size': orig_size, 'compress_overhead': all_start.elapsed_time(all_end), 'name': name}

    def decompress(self, tensor, ctx):
        ## use the code below to do actually decompression
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()

        # # Find the number of elements in the original tensor
        d = 1
        for width in ctx['size']:
            d *= width
        compressed_num = int(self.kp * d)

        if d < 0:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)

            # index_copy_(dim: _int, index: Tensor, source: Tensor) -> Tensor
            res.index_copy_(0, (tensor[:compressed_num]).long().clamp(max=d-1), tensor[compressed_num:2*compressed_num])

        res /= self.nclients        

        all_end.record()
        torch.cuda.synchronize()
        ctx['decompress_overhead'] = all_start.elapsed_time(all_end)
        return res.view(ctx['size'])

################################################################################
################################################################################

class TopKCompressor(Compressor):
    def __init__(self, params):
        self.kp = params['kp']
        self.ef = params.get('ef', True)
        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.nclients = 1
        
        if self.ef:
            
            self.errors = {}

    """
    This function returns a tensor of tuples (index, value), i.e.,
    the 2*i-th element is the index of the top i-th coordinate of the input tensor
    and the (2*i+1)-th element if the value of the top i-th coordinate.
    """
    def compress(self, tensor, name, info=None):
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()

        # print("compress", name)
        # print(tensor)

        orig_size = tensor.size()
        tensor = tensor.view(-1)
        d = tensor.numel()
        compressed_num = int(self.kp * d)
        if d < 0:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)

            if self.ef:
                self.errors[name] = tensor + self.errors.get(name, 0)
                sort, idx = self.errors[name].abs().sort(descending=True)
                res[:compressed_num] = idx[:compressed_num]
                res[compressed_num : 2*compressed_num] = self.errors[name][idx[:compressed_num]]

                self.errors[name][idx[:compressed_num]] = 0

            else:
                sort, idx = tensor.abs().sort(descending=True)
                res[:compressed_num] = idx[:compressed_num]
                res[compressed_num : 2*compressed_num] = tensor[idx[:compressed_num]]
        
        all_end.record()
        torch.cuda.synchronize()

        return res, {'size': orig_size, 'compress_overhead': all_start.elapsed_time(all_end), 'name': name}

    def decompress(self, tensor, ctx):
        ## use the code below to do actually decompression
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()

        # # Find the number of elements in the original tensor
        d = 1
        for width in ctx['size']:
            d *= width
        compressed_num = int(self.kp * d)

        if d < 0:
            res = tensor.detach().clone()
        else:
            res = torch.zeros(size=(d,), device=tensor.device)

            # index_copy_(dim: _int, index: Tensor, source: Tensor) -> Tensor
            res.index_copy_(0, (tensor[:compressed_num]).long().clamp(max=d-1), tensor[compressed_num:2*compressed_num])

        res /= self.nclients        

        all_end.record()
        torch.cuda.synchronize()
        ctx['decompress_overhead'] = all_start.elapsed_time(all_end)
        # print(res)
        return res.view(ctx['size'])


################################################################################
################################################################################

class TerngradCompressor(Compressor):

    def __init__(self, params=None):

        self.d = params['d']
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.ef = params.get('ef', True)
        self.nclients = 1

        if self.ef:
            
            self.errors = {}
    
    def compress(self, grad, name=None, info=None): 

        orig_size = grad.size()
        grad_max = info["grad_max"]
        if grad_max == 0.0:
            # avoid divide by zero
            grad_max = 1.0
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()

        if self.ef:
            self.errors[name] = grad + self.errors.get(name, 0)
            grad = self.errors[name]

            ### extract max and abs => grad_max is s_t
            grad_abs = grad.abs()

            ### randomized rounding
            # each element of b_t indepenently follows the Bernoulli distribution:
            # P(b_tk = 1 | g_t) = |g_tk|/s_t
            # P(b_tk = 0 | g_t) = 1 - |g_tk|/s_t
            p = torch.clamp(grad_abs/grad_max, 0, 1)
            b = torch.bernoulli(p)

            ### pack coordinates
            res = grad.sign()*b+1

            self.errors[name] -= grad_max*(res-1)
        
        else:
    
            ### extract max and abs => grad_max is s_t
            grad_abs = grad.abs()
    
            ### randomized rounding
            # each element of b_t indepenently follows the Bernoulli distribution:
            # P(b_tk = 1 | g_t) = |g_tk|/s_t
            # P(b_tk = 0 | g_t) = 1 - |g_tk|/s_t
            p = torch.clamp(grad_abs/grad_max, 0, 1)
            b = torch.bernoulli(p)

            ### pack coordinates
            res = grad.sign()*b+1
    
        all_end.record()
        torch.cuda.synchronize()

        return res, {'size': orig_size, 'compress_overhead': all_start.elapsed_time(all_end), 'name': name, 'scale': grad_max}

    def decompress(self, tensor, ctx):
        all_start = torch.cuda.Event(enable_timing=True)
        all_end = torch.cuda.Event(enable_timing=True)
        all_start.record()  

        # # Find the number of elements in the original tensor
        d = 1
        for width in ctx['size']:
            d *= width
        
        tensor = tensor.float()

        # Note that we are substracting tensor by nclients since we used 0 for -1, 1 for 0, and 2 for 1
        res = (tensor-self.nclients) * ctx['scale'] / self.nclients

        all_end.record()
        torch.cuda.synchronize()
        ctx['decompress_overhead'] = all_start.elapsed_time(all_end)

        return res.view(ctx['size'])


################################################################################
################################################################################

NUM_ROTATIONS = 20

class Hadamard:
    """
    Hardware-Aware Bilateral Hadamard Transform.
    Uses dense matrix multiplication on blocks to leverage Tensor Cores.
    """
    def __init__(self, dim, seed, device, block_size=128):
        self.d = dim
        self.device = device
        self.block_size = block_size
        
        # Generator for random signs
        self.prng = torch.Generator(device=device)
        self.prng.manual_seed(seed)
        
        # Pre-compute dense Hadamard block (H @ H.T = I * block_size)
        # Using pure torch to avoid external imports
        self.H_block = self._generate_hadamard(block_size).to(device=device, dtype=torch.float16)
        self.scale = 1.0 / np.sqrt(block_size)
        
        # Pre-allocate random signs buffer (resize dynamically if needed)
        # 2*Bernoulli(0.5) - 1 gives {-1, 1}
        pad_dim = int(np.ceil(dim / block_size) * block_size)
        self.random_signs = 2 * torch.bernoulli(
            torch.full((pad_dim,), 0.5, device=device), generator=self.prng
        ).half() - 1

    def _generate_hadamard(self, n):
        """Recursively generates Hadamard matrix."""
        h = torch.tensor([[1.0]])
        while h.size(0) < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        return h

    def _pad(self, vec):
        """Pads vector to be a multiple of block_size."""
        n = vec.numel()
        pad_len = (self.block_size - (n % self.block_size)) % self.block_size
        if pad_len > 0:
            return torch.nn.functional.pad(vec, (0, pad_len)), n
        return vec, n

    def rht(self, vec):
        """
        Forward Transform: Y = H * (D * X)
        Executed via Block Matrix Multiplication for Tensor Core acceleration.
        """
        vec = vec.half()
        vec_padded, orig_len = self._pad(vec)
        curr_len = vec_padded.numel()

        # Resize signs buffer if necessary
        if curr_len > self.random_signs.numel():
             self.random_signs = 2 * torch.bernoulli(
                torch.full((curr_len,), 0.5, device=self.device), generator=self.prng
            ).half() - 1

        # 1. Randomized sign flipping (D * X)
        signs = self.random_signs[:curr_len]
        vec_padded = vec_padded * signs
        
        # 2. Block Matrix Multiplication (Tensor Core Op)
        # Reshape [N] -> [N/B, B]
        matrix_view = vec_padded.view(-1, self.block_size)
        
        with torch.cuda.amp.autocast():
            # [N/B, B] @ [B, B] -> [N/B, B]
            transformed = torch.matmul(matrix_view, self.H_block)
            
        # Flatten and scale
        return transformed.view(-1) * self.scale, orig_len

    def irht(self, vec, orig_len=None):
        """
        Inverse Transform: X = D * (H^T * Y)
        """
        vec = vec.half()
        vec_padded, _ = self._pad(vec)
        
        # 1. Block Matrix Multiplication
        matrix_view = vec_padded.view(-1, self.block_size)
        
        with torch.cuda.amp.autocast():
            # H is symmetric, so H^T = H
            transformed = torch.matmul(matrix_view, self.H_block)
            
        res = transformed.view(-1) * self.scale
        
        # 2. Inverse sign flipping
        signs = self.random_signs[:res.numel()]
        res = res * signs
        
        if orig_len:
            return res[:orig_len]
        return res


class NewINCACompressor(Compressor):
    """
    Hardware-Aware Gradient Compression (HAGC) implementation.
    Integrates Error Feedback, Blocked RHT, and Stochastic Quantization.
    """
    def __init__(self, params):
        self.use_bps_server = params.get('use_bps_server', True)
        self.use_compressor_list = params.get('use_compressor_list', False)
        self.device = params.get('device', 'cuda')
        self.d = params['d']

        # Handle large tensors by splitting
        if self.d > (8 * 2 ** 20):
            self.compressor_num = self.d // (8 * 2 ** 20)
            self.d = (8 * 2 ** 20)
            self.use_compressor_list = True

        self.seed = params.get('seed', 42)
        self.prng = torch.Generator(device=self.device)
        self.prng.manual_seed(self.seed)
        self.ef = params.get('ef', True)
        
        self.dynamic_quantization = params.get('dynamic_quantization', True)
        self.quantization_levels = params.get('quantization_levels', 8)
        self.overflow_frequency = params.get('overflow_frequency', 32)
        self.smaxval = params.get('max_val', 16)
        self.table_size = params.get('table_size', 1001)

        # Initialize Hardware-Aware Hadamard with block size 128
        self.hadamard = Hadamard(self.d, self.seed, self.device, block_size=128)

        if self.ef:
            self.errors = {}

        # Load quantization tables
        self.fn_prefix = []
        self.fn_prefix.append(params.get('table_dir', '.'))
        self.fn_prefix.append('{}_tablesize_{}_maxval_{}_qlevels_{}_ofreq_'.format(
            self.table_size, self.smaxval, self.quantization_levels, self.overflow_frequency))
        fn = "/".join(self.fn_prefix)

        # Initialize Sender/Receiver tables
        self.sender_prng = torch.Generator(device=self.device)
        try:
            self.sender_table_X, self.sender_table_p, self.data = self.sender_table(fn, self.device)
            self.half_table_size = (self.sender_table_X.numel() - 1) // 2
            self.recv_table = self.receiver_table(fn, self.device)
        except Exception:
            # Handle missing table files if necessary
            pass

        self.nclients = params.get('nclients', 10)
        print("Quantization levels:", self.quantization_levels)

    def sender_table(self, prefix, device):
        sender_table_X = torch.load(prefix + 'sender_table_X.pt').to(device)
        sender_table_p = torch.load(prefix + 'sender_table_p.pt').to(device)
        data = eval(open(prefix + 'data.txt').read())
        return sender_table_X, sender_table_p, data

    def receiver_table(self, prefix, device):
        return torch.load(prefix + 'recv_table.pt').to(device)

    def rvec_compress(self, tensor, info=None):
        """Performs randomized vector compression with dynamic quantization."""
        dim = tensor.numel()
        
        # Dynamic range adjustment
        if self.dynamic_quantization:
            max_val = max(abs(tensor.max().item()), abs(tensor.min().item()))
            max_coordinate = max_val
        else:
            max_coordinate = self.data['T']
            
        min_coordinate = -max_coordinate
        max_norm = info.get('max_norm', 1.0)
        scale = np.sqrt(dim) / max_norm if max_norm > 0 else 1.0

        # Normalize
        tensor *= scale

        # Check for overflow
        overflow_p = ((tensor > max_coordinate).sum() + (tensor < min_coordinate).sum()) / float(dim)
        if overflow_p > 0:
            tensor = torch.clamp(tensor, min=min_coordinate, max=max_coordinate)

        # Adjust delta for quantization step if Error Feedback is enabled
        if self.ef:
            if overflow_p > 0.01:
                self.data['delta'] *= 1.1
            else:
                self.data['delta'] *= 0.9

        # Quantize
        delta = max(1e-6, tensor.std().item() / np.sqrt(dim))
        tensor /= delta
        
        # Stochastic Rounding
        p = tensor - tensor.floor()
        threshold = 0.5 + (0.5 * (tensor - tensor.floor()).sign())
        tensor = tensor.floor() + torch.bernoulli(torch.clamp(p - threshold, 0, 1))

        # Map to quantization table
        idx = (tensor + self.half_table_size).long().clamp(0, self.sender_table_X.numel() - 1)
        X = torch.take(self.sender_table_X, idx)
        p_X = torch.take(self.sender_table_p, idx)
        X += torch.bernoulli(p_X).int()

        return X, scale

    def compress(self, tensor, name, info=None):
        if not tensor.is_cuda:
            return tensor, None
            
        tensor = tensor.view(-1)
        orig_dim = tensor.numel()

        if info.get('max_norm', 0.0) == 0.0:
            return torch.zeros_like(tensor), {'name': name, 'scale': 1.0}

        # 1. Error Feedback Compensation
        if self.ef:
            if name not in self.errors:
                self.errors[name] = torch.zeros_like(tensor)
            tensor = tensor + self.errors[name]

        # 2. Hardware-Aware Transform (Replaces recursive RHT)
        # Returns transformed tensor and length including padding
        transformed, _ = self.hadamard.rht(tensor)
        
        # 3. Quantization
        quantized, scale = self.rvec_compress(transformed, info)
        
        # 4. Error Update (Local Decompression)
        if self.ef:
            idx = quantized.long()
            # Dequantize to float
            temp_val = torch.take(self.recv_table, idx).float() - self.smaxval / 2
            
            # Inverse Transform to recover estimated gradient
            recovered = self.hadamard.irht(temp_val / scale * self.data['inc'], orig_dim)
            
            # Update residual
            self.errors[name] = tensor - recovered

        return quantized.float(), {'name': name, 'scale': scale, 'dim': orig_dim}

    def decompress(self, tensor, ctx):
        if not tensor.is_cuda:
            return tensor
            
        tensor = tensor.float().view(-1)
        
        # 1. Dequantize and Average (AllReduce semantic)
        tensor = (tensor / self.nclients) - self.smaxval / 2
        
        # 2. Inverse Transform
        # Handle partitioned tensors if necessary (local_size)
        chunk_size = tensor.numel() // ctx.get('local_size', 1)
        max_norms = ctx.get('max_norms', [1.0])
        
        for i in range(ctx.get('local_size', 1)):
            start = i * chunk_size
            end = (i + 1) * chunk_size
            
            if max_norms[i] == 0.0:
                tensor[start:end].zero_()
            else:
                scale = np.sqrt(chunk_size) / max_norms[i]
                segment = tensor[start:end]
                
                # Apply Inverse RHT via Block MatMul
                tensor[start:end] = self.hadamard.irht(
                    segment / scale * self.data['inc'], chunk_size
                )

        return tensor

class FP16Compressor(Compressor):
    """Compress all floating point gradients to 16-bit."""
    @staticmethod
    def compress(tensor, name=None, max_norm=0.0):
        """Downcasts the tensor to 16-bit."""
        tensor_compressed = tensor
        if tensor.dtype.is_floating_point:
            # Only allow compression from other floating point types
            tensor_compressed = tensor.type(torch.float16)
        #print("torch fp16 compress")
        return tensor_compressed, tensor.dtype

    @staticmethod
    def decompress(tensor, ctx):
        """Upcasts the tensor to the initialization dtype."""
        tensor_decompressed = tensor
        dtype = ctx
        if dtype.is_floating_point:
            tensor_decompressed = tensor.type(dtype)
        #print("torch fp16 decompress")
        return tensor_decompressed


class Compression(object):
    """Optional gradient compression algorithm used during push_pull."""

    """Do not compress the gradients. This is the default."""
    none = NoneCompressor

    """Compress all gradients using new INCA."""
    newinca = NewINCACompressor

    """Compress all floating point gradients to 16-bit."""
    fp16 = FP16Compressor

    """Compress all gradients using the topk compressor."""
    topk = TopKCompressor

    """Compress all gradients using the terngrad compressor."""
    terngrad = TerngradCompressor