import torch
import pytorch_lightning as pl
from models.components.model import MASNet, LossNet
from models.engine import structure_loss
from models.save_img import save_test_sample
from sklearn.metrics import confusion_matrix
from torchmetrics import MeanMetric
from omegaconf import DictConfig
from datetime import datetime
import os

class MASNetLitModule(pl.LightningModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters()
        self.model = MASNet()
        self.loss_net = LossNet()
        self.loss_net.eval()
        for p in self.loss_net.parameters():
            p.requires_grad = False

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.threshold = cfg.threshold

        self.validation_step_outputs = []
        self.test_step_outputs = []


    def forward(self, x):
        return self.model(x)

    def on_train_epoch_start(self):
        current_epoch = self.current_epoch
        print(f"start Epoch {current_epoch + 1} / {self.trainer.max_epochs}")
        self.train_loss.reset()

    def on_validation_epoch_start(self):
        current_epoch = self.current_epoch
        if self.trainer.sanity_checking:
            print("Sanity check: 验证数据加载是否正常...")
        else:
            print(f"start validation: ")
        self.val_loss.reset()

    def on_test_epoch_start(self):
        self.test_loss.reset()

    def model_step(self, batch):
        images, targets = batch
        output = self.model(images)
        loss1u = structure_loss(output, targets)
        loss2u = self.loss_net(torch.sigmoid(output), targets)
        total_loss = loss1u + 0.1 * loss2u
        return total_loss, output, targets

    def training_step(self, batch, batch_idx):
        loss, _, _ = self.model_step(batch)
        self.train_loss(loss)
        self.log("train_loss", self.train_loss.compute(), on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, pred_logits, targets = self.model_step(batch)
        self.validation_step_outputs.append({
            'loss': loss,
            'pred_logits': pred_logits.detach(),
            'targets': targets.detach()
        })
        self.log("val_loss", self.val_loss(loss), on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            self.validation_step_outputs.clear()
            return

        if not self.validation_step_outputs:
            return

        losses = torch.stack([x['loss'] for x in self.validation_step_outputs])
        pred_logits = torch.cat([x['pred_logits'] for x in self.validation_step_outputs], dim=0)
        targets = torch.cat([x['targets'] for x in self.validation_step_outputs], dim=0)
        avg_loss = losses.mean().item()

        preds = torch.sigmoid(pred_logits).cpu().numpy().reshape(-1)
        gts = targets.cpu().numpy().reshape(-1)
        y_pred = (preds >= self.threshold).astype(int)
        y_true = (gts >= 0.5).astype(int)

        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        except ValueError:
            tn = fp = fn = tp = 0

        eps = 1e-8
        accuracy = (tn + tp) / (tn + fp + fn + tp + eps)
        sensitivity = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        f1_or_dsc = (2 * tp) / (2 * tp + fp + fn + eps)
        miou = tp / (tp + fp + fn + eps)

        current_epoch = self.current_epoch
        log_info = (
            f"val epoch: {current_epoch}, "
            f"loss: {avg_loss:.6f}, "
            f"miou: {miou:.6f}, "
            f"f1_or_dsc: {f1_or_dsc:.6f}, "
            f"accuracy: {accuracy:.6f}, "
            f"specificity: {specificity:.6f}, "
            f"sensitivity: {sensitivity:.6f}, "
            f"confusion_matrix: [[{tn}, {fp}], [{fn}, {tp}]]"
        )
        print(log_info)

        self.log_dict({
            "val_miou": miou,
            "val_f1": f1_or_dsc,
            "val_accuracy": accuracy,
            "val_sensitivity": sensitivity,
            "val_specificity": specificity,
            "val_loss_epoch": avg_loss
        }, on_epoch=True, prog_bar=False)

        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx):

        images, targets = batch
        pred_logits = self.model(images)
        loss1u = structure_loss(pred_logits, targets)
        loss2u = self.loss_net(torch.sigmoid(pred_logits), targets)
        loss = loss1u + 0.1 * loss2u

        self.test_step_outputs.append({
            'loss': loss,
            'pred_logits': pred_logits.detach(),
            'targets': targets.detach()
        })

        all_preds_sigmoid = torch.sigmoid(pred_logits)

        save_dir = os.path.join(self.cfg.work_dir, 'test_results', datetime.now().strftime("%Y%m%d_%H%M%S"))

        os.makedirs(save_dir, exist_ok=True)

        for i in range(images.size(0)):
            global_sample_idx = batch_idx * self.cfg.data.batch_size + i
            save_test_sample(
                image_tensor=images[i],
                mask_tensor=targets[i],
                pred_tensor=all_preds_sigmoid[i],
                sample_idx=global_sample_idx,
                save_dir=save_dir,
                dataset_name=self.cfg.data.datasets.split('/')[-1],
                threshold=self.threshold,
                test_data_name=f"batch_{batch_idx}_idx_{i}"
            )

        self.log("test/loss", self.test_loss(loss), on_epoch=True, prog_bar=True)
        return loss

    def on_test_epoch_end(self):
        if self.trainer.sanity_checking:
            self.test_step_outputs.clear()
            return

        if not self.test_step_outputs:
            return

        losses = torch.stack([x['loss'] for x in self.test_step_outputs])
        pred_logits = torch.cat([x['pred_logits'] for x in self.test_step_outputs], dim=0)
        targets = torch.cat([x['targets'] for x in self.test_step_outputs], dim=0)
        avg_loss = losses.mean().item()

        preds = torch.sigmoid(pred_logits).cpu().numpy().reshape(-1)
        gts = targets.cpu().numpy().reshape(-1)
        y_pred = (preds >= self.threshold).astype(int)
        y_true = (gts >= 0.5).astype(int)

        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        except ValueError:
            tn = fp = fn = tp = 0

        eps = 1e-8
        accuracy = (tn + tp) / (tn + fp + fn + tp + eps)
        sensitivity = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        f1_or_dsc = (2 * tp) / (2 * tp + fp + fn + eps)
        miou = tp / (tp + fp + fn + eps)

        current_epoch = self.current_epoch
        log_info = (
            f"test epoch: {current_epoch}, "
            f"loss: {avg_loss:.6f}, "
            f"miou: {miou:.6f}, "
            f"f1_or_dsc: {f1_or_dsc:.6f}, "
            f"accuracy: {accuracy:.6f}, "
            f"specificity: {specificity:.6f}, "
            f"sensitivity: {sensitivity:.6f}, "
            f"confusion_matrix: [[{tn}, {fp}], [{fn}, {tp}]]"
        )
        print(log_info)

        self.log_dict({
            "test_miou": miou,
            "test_f1": f1_or_dsc,
            "test_accuracy": accuracy,
            "test_sensitivity": sensitivity,
            "test_specificity": specificity,
            "test_loss_epoch": avg_loss
        }, on_epoch=True, prog_bar=False)

        self.test_step_outputs.clear()


    def predict_step(self, batch, batch_idx):
        loss, preds, targets = self.model_step(batch)
        return preds

    def configure_optimizers(self):
        opt_cfg = self.cfg.optimizer
        if opt_cfg.name == "AdamW":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=opt_cfg.lr,
                betas=opt_cfg.betas,
                eps=opt_cfg.eps,
                weight_decay=opt_cfg.weight_decay,
            )
        elif opt_cfg.name == "RMSprop":
            optimizer = torch.optim.RMSprop(
                self.parameters(),
                lr= opt_cfg.lr,
                momentum=opt_cfg.momentum,
                alpha=opt_cfg.alpha,
                eps=opt_cfg.eps,
                centered=opt_cfg.centered,
                weight_decay=opt_cfg.weight_decay,
            )
        else:
            raise NotImplementedError(f"Optimizer {opt_cfg.name} not implemented")

        sch_cfg = self.cfg.scheduler
        if sch_cfg.name == "CosineAnnealingLR":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=sch_cfg.T_max,
                eta_min=sch_cfg.eta_min,
            )
        elif sch_cfg.name == "MultiStepLR":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=sch_cfg.milestones,  # – List of epoch indices. Must be increasing.
                gamma=sch_cfg.gamma,  # – Multiplicative factor of learning rate decay. Default: 0.1.
                last_epoch=sch_cfg.last_epoch,
            )
        else:
            raise NotImplementedError(f"Scheduler {sch_cfg.name} not implemented")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
        }


    # def configure_optimizers(self):
    #     opt_cfg = self.cfg.optimizer
    #     if opt_cfg.name == "AdamW":
    #         optimizer = torch.optim.AdamW(
    #             self.parameters(),
    #             lr=opt_cfg.lr,
    #             betas=opt_cfg.betas,
    #             eps=opt_cfg.eps,
    #             weight_decay=opt_cfg.weight_decay,
    #         )
    #     else:
    #         raise NotImplementedError(f"Optimizer {opt_cfg.name} not implemented")

    #     sch_cfg = self.cfg.scheduler
    #     if sch_cfg.name == "CosineAnnealingLR":
    #         scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #             optimizer,
    #             T_max=sch_cfg.T_max,
    #             eta_min=sch_cfg.eta_min,
    #         )
    #     else:
    #         raise NotImplementedError(f"Scheduler {sch_cfg.name} not implemented")

    #     return {
    #         "optimizer": optimizer,
    #         "lr_scheduler": {
    #             "scheduler": scheduler,
    #             "interval": "epoch",
    #             "frequency": 1,
    #         }
    #     }





