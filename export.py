import torch
import torch.nn as nn
import utils, resnet, pretrain_resnet, mlp
from pathlib import Path
    

if __name__ == '__main__':
    debug = False
    if debug:
        path = Path(r"checkpoints\mnist\linear_784-300-10_hybrid_optim\final_2026-05-15_17-25-41")
        MODEL = mlp.build_model()
        model, cfg = utils.load_checkpoint(path, MODEL)
        import datasets
        test_loader = utils.ImageDatasetPrep(
            datasets.mnist_train,
            datasets.mnist_test,
            cfg.train_val_split_seed,
        ).load_test_data()
        print(utils.evaluate(model, test_loader, nn.CrossEntropyLoss()))
    
    else:
        path = Path(r"checkpoints\cifar10\resnet_fixedValsetNormalization\final_val_acc_closeTo90_2026-05-26_20-06-03")
        MODEL = resnet.ResNet()
        MODEL.eval()
        model, _ = utils.load_checkpoint(path, MODEL)
        example = torch.randn(10, 3, 32, 32)    # 10 cifar images
        export_path = "export/cifar10_resnet.pt"
        
        # save as torch trace
        traced_model = torch.jit.trace(model, example)
        traced_model.save(export_path)
        
        # save as onnx
        # torch.onnx.export(
        #     model,
        #     example,
        #     export_path,
        #     export_params=True,
        #     opset_version=17,
        #     input_names=["input"],
        #     output_names=["output"],
        #     do_constant_folding=True,
        #     dynamic_axes={
        #         "input": {0: "batch_size"},
        #         "output": {0: "batch_size"},
        #     }
        # )
        