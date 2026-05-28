import torch
import random
import utils


def start_training(
    model,
    train_dataset,
    test_dataset,
    dataset_name,
    model_name,
    checkpoint_prefix,
    criterion_class,
    optim_class,
    optim_configs,
    scheduler_class,
    scheduler_configs,
    num_epoch_this_time=30,
    validate=True,
    validate_freq=2,
    train_log=True,
    train_log_freq=2,
    save=True,
    batch_size=64,
    dataloader_num_workers=0,
    flatten_transform=False,
):
    
    """Args:           
          - optim_configs: A tuple and a dictionary containing **args, **kwargs for the optimizer,
            except the model parameters field. (Starting training from scratch only, since old optimizer state dict
            would be loaded if continue training.)
    """
    seed = random.randint(0, 2 ** 32 - 1)
    
    data_prep = utils.ImageDatasetPrep(
        train_dataset,
        test_dataset,
        seed,
        flatten=flatten_transform,
        num_workers=dataloader_num_workers,
        batch_size=batch_size,
    )
    
    train_loader, val_loader = data_prep.load_train_validation_data()
    
    optimizer = optim_class(model.parameters(), *optim_configs[0], **optim_configs[1])
    scheduler = scheduler_class(optimizer, *scheduler_configs[0], **scheduler_configs[1])
    cfg = utils.TrainConfig(
        criterion_instance=criterion_class(),
        optimizer=optimizer,
        scheduler=scheduler,
        num_epoch_this_time=num_epoch_this_time,
        validate=validate,
        validation_dataloader=val_loader,
        validate_freq=validate_freq,
        train_log=train_log,
        train_log_freq=train_log_freq,
        train_val_split_seed=seed,
    )
    
    utils.train(
        model,
        train_loader,
        cfg,
        dataset_name,
        model_name,
        checkpoint_prefix,
        save=save,
    )
    test_model(model, train_dataset, test_dataset, cfg.train_val_split_seed, cfg.criterion_instance)

    

def resume_training(
    checkpoint_path,
    model_instance,
    train_dataset,
    test_dataset,
    model_name,
    dataset_name,
    checkpoint_prefix,
    optim_class=None,
    scheduler_class=None,
    scheduler_configs=None,
    new_optim_class=None,
    new_optim_configs=None,
    new_scheduler_class=None,
    new_scheduler_configs=None,
    validate=True,
    save=True,
    num_epoch_this_time=30,
    validate_freq=2,
    train_log=True,
    train_log_freq=2,
    batch_size=64,
    dataloader_num_workers=0,
    flatten_transform=False,
):
    """Note:
    1. If using the previous optimizer/scheduler, fill in optim_class and/or scheduler_class and scheduler_cinfigs.
    2. If using new optimizer/scheduler type or configs, set the 3 fields above to None, and fill in new_optim_class,
    new_optim_configs and/or new_scheduler_class, new_scheduler_configs.
        - if previous training did not use a scheduler, choose option 1.
    3. If using a new optimizer, the previous scheduler will be tossed. Resume with either no scheduler or a new scheduler
        - in the latter case, new_scheduler_class and new_scheduler_configs must be given.
        
    Note that optimizer must be given in either way, while scheduler is optional. 
    That is, scheduler-related fields can all be set to None.
    """
    if not (optim_class or new_optim_class):
        raise RuntimeError("Either optim_class (reuse the previous optimizer) or new_optim_class (use a new optimizer) must be given.")
    model, cfg = utils.load_checkpoint(
        path=checkpoint_path, 
        model=model_instance,
        optim_class=optim_class,
        scheduler_class=scheduler_class,
        scheduler_configs=scheduler_configs,
    )
    
    cfg.validate = validate
    cfg.validate_freq = validate_freq
    cfg.train_log = train_log
    cfg.train_log_freq = train_log_freq
    cfg.num_epoch_this_time = num_epoch_this_time
    
    # override the None fields in TrainConfig in the case of using entirely new optimizer/scheduler
    if new_optim_class and new_optim_configs:
        cfg.optimizer = new_optim_class(model.parameters(), *new_optim_configs[0], **new_optim_configs[1])
        cfg.scheduler = None   # since a new optimizer is used, cannot use the previous scheduler.
    elif new_optim_class:
        raise RuntimeError("new_optim_configs need to be provided to instantiate a new optimizer.")
    if new_scheduler_class and new_scheduler_configs:
        cfg.scheduler = new_scheduler_class(cfg.optimizer, *new_scheduler_configs[0], **new_scheduler_configs[1])
    elif new_scheduler_class:
        raise RuntimeError("new_scheduler_configs need to be provided to instantiate a new scheduler.")
    
    # train-validation split must be the same across all runs of the smae model
    data_prep = utils.ImageDatasetPrep(
        train_dataset,
        test_dataset,
        seed=cfg.train_val_split_seed,
        flatten=flatten_transform,
        num_workers=dataloader_num_workers,
        batch_size=batch_size,
    )
    
    train_loader, val_loader = data_prep.load_train_validation_data()
    cfg.validation_dataloader = val_loader
    
    utils.train(
        model,
        train_loader,
        cfg,
        dataset_name,
        model_name,
        checkpoint_prefix,
        save=save
    )
    
    test_model(model, train_dataset, test_dataset, cfg.train_val_split_seed, cfg.criterion_instance)

def test_model(model, train_dataset, test_dataset, train_val_split_seed, criterion_instance, show_confidence_dist=False, 
               dataloader_num_workers=0, batch_size=32):
    data_prep = utils.ImageDatasetPrep(
        train_dataset,
        test_dataset,
        seed=train_val_split_seed,
        flatten=False,
        num_workers=dataloader_num_workers,
        batch_size=batch_size,
    )
    test_loader = data_prep.load_test_data()
    acc, loss = utils.evaluate(model, test_loader, criterion_instance=criterion_instance, show_confidence_dist=show_confidence_dist)
    print(f"Test result: Acc {acc * 100}%, Loss {loss}")
    
def log_info(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    
    print('-' * 50)
    print("Basic info:")
    print(f"Best train loss and acc: {checkpoint['best_train_loss']}, {checkpoint['best_train_acc']}")
    print(f"Best validation loss and acc: {checkpoint['best_loss']}, {checkpoint['best_acc']}")
    print(f"Criterion: {checkpoint['criterion']}")
    print(f"Num epochs trained: {checkpoint['total_num_epoch']}")
    print(f"Train-validation split seed: {checkpoint['train_test_split_seed']}")
    print('-' * 50)
    print("Optimizer info:")
    for i, group in enumerate(checkpoint['optimizer_state_dict']['param_groups']):
        print(f"Group {i + 1}:")
        for key, val in group.items():
            if key != 'params':
                print(f"{key}: {val}")
        
    scheduler = checkpoint['scheduler_state_dict']
    if scheduler:
        print('-' * 50)
        print("Scheduler info:")
        for key, val in scheduler.items():
            print(f"{key}: {val}")
        