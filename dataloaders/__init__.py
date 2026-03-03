from dataloaders.video_list import get_loader, test_dataset, EvalDataset, test_dataset_long

def test_dataloader(args):   
    test_loader = test_dataset(dataset=args.dataset,
                              testsize=args.testsize)
    print('Test with %d image pairs' % len(test_loader))
    return test_loader

def video_dataloader_long(args):
    train_loader = get_loader(dataset=args.dataset,
                              batchsize=args.batchsize,
                              trainsize=args.trainsize,
                              window_length=args.window_length
                              )
    val_loader = test_dataset_long(dataset=args.dataset,
                                   testsize=args.trainsize,
                                   input_length=args.window_length
                              )
    print('Training with %d image pairs' % len(train_loader))
    print('Val with %d image pairs' % len(val_loader))
    return train_loader, val_loader

def video_testloader_long(args):
    val_loader = test_dataset_long(dataset=args.dataset,
                                   testsize=args.trainsize,
                                   input_length=args.window_length
                                   )
    print('Val with %d image pairs' % len(val_loader))
    return val_loader