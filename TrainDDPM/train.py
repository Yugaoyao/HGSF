import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from accelerate import Accelerator
from diffusers import DDPMScheduler, UNet2DModel
from diffusers.optimization import get_scheduler
from datasets import load_dataset
from PIL import Image
import argparse
from data import load_data

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default='')
    parser.add_argument("--output_dir", type=str, default="./my_trained_model", help="模型保存路径")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--save_image_epochs", type=int, default=10)
    parser.add_argument("--save_model_epochs", type=int, default=20)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    args = parser.parse_args()
    return args

def preprocess_images(examples):
    preprocess = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
        transforms.ToTensor(), 
        transforms.Normalize([0.5], [0.5])
    ])
    images = [preprocess(image.convert("RGB")) for image in examples["image"]]
    return {"images": images}

def collate_fn(examples):
    images = torch.stack([example["images"] for example in examples])
    return {"images": images}

def main():
    args = parse_args()
    args.output_dir = "./" + args.dataset + "/" + args.output_dir
    
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=1,
        log_with="tensorboard",
        project_dir=os.path.join(args.output_dir, "logs")
    )
    
    train_dataloader = load_data(
        '/',
        args.dataset,
        phase='train'
    )
    
    model = UNet2DModel(
        sample_size=224,  
        in_channels=3,
        out_channels=3,
        layers_per_block=2, 
        block_out_channels=(64, 128, 256, 256), 
        down_block_types=(
            "DownBlock2D",  
            "DownBlock2D",   
            "DownBlock2D", 
            "AttnDownBlock2D", 
        ),
        up_block_types=(
            "AttnUpBlock2D", 
            "UpBlock2D", 
            "UpBlock2D", 
            "UpBlock2D", 
        ),
    )
    
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=1500,
        num_training_steps=(len(train_dataloader) * args.num_epochs),
    )
    
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    
    global_step = 0
    for epoch in range(args.num_epochs):
        model.train()
        for step, batch in enumerate(train_dataloader):
            clean_images = batch["images"]

            timesteps = torch.randint(0, noise_scheduler.num_train_timesteps, (clean_images.shape[0],), device=clean_images.device).long()
            noise = torch.randn_like(clean_images)
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            noise_pred = model(noisy_images, timesteps).sample
            loss = F.mse_loss(noise_pred, noise)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            global_step += 1
            
            if accelerator.is_main_process and global_step % 100 == 0:
                print(f"Epoch {epoch}/{args.num_epochs}, Step {global_step}, Loss: {loss.item():.4f}")
        
        if accelerator.is_main_process and (epoch + 1) % args.save_image_epochs == 0:
            print(f"\n生成 Epoch {epoch} 的示例图像...")
            model.eval()
            generator = torch.Generator(device=accelerator.device).manual_seed(0)
            sample = torch.randn(
                args.eval_batch_size,
                model.module.in_channels if hasattr(model, "module") else model.in_channels,
                args.resolution,
                args.resolution,
                device=accelerator.device,
                generator=generator,
            )
            noise_scheduler.set_timesteps(50)
            for t in noise_scheduler.timesteps:
                with torch.no_grad():
                    residual = model(sample, t).sample
                    sample = noise_scheduler.step(residual, t, sample).prev_sample
            generated_images = (sample / 2 + 0.5).clamp(0, 1)
            save_dir = os.path.join(args.output_dir, "samples", f"epoch_{epoch+1}")
            os.makedirs(save_dir, exist_ok=True)
            for i, img_tensor in enumerate(generated_images):
                img = transforms.ToPILImage()(img_tensor.cpu())
                img.save(os.path.join(save_dir, f"generated_{i}.png"))
            print(f"{save_dir}")
        
        if accelerator.is_main_process and (epoch + 1) % args.save_model_epochs == 0:
            pipeline = DDPMPipeline(unet=accelerator.unwrap_model(model), scheduler=noise_scheduler)
            pipeline.save_pretrained(os.path.join(args.output_dir, f"checkpoint-{epoch+1}"))
            print(f"{args.output_dir}/checkpoint-{epoch+1}")
    
    if accelerator.is_main_process:
        pipeline = DDPMPipeline(unet=accelerator.unwrap_model(model), scheduler=noise_scheduler)
        pipeline.save_pretrained(args.output_dir)
        print(f"\n {args.output_dir}")
    
if __name__ == "__main__":
    from diffusers import DDPMPipeline
    args = parse_args()
    main()