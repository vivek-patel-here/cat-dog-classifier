# CNN based Cat Dog Classifier

### Dataset Used :-
    - Cat vs Dog 

### Folder Structure 
Reference from the root directory.
```

- Training dataset : 
                - data/train/cat
                - data/train/dog

- Test dataset :
                - data/test/cat
                - data/test/dog

```


### code 

- Train.py : This file contains code for the CNN model built from scratch using pytorch for cat dog classification.

- transfer_learning.py : This file contains code for the same classification but using efficient_netB1 model with the imagenet weights .

### Miscellenious

- Both the models are saved in the same directory , which can be used for building an inference system 

- Result : Simple CNN give accuracy of 90% whereas transfer learning model give accuracy of 100% 
- The test dataset is little small that's why pretrained model gives 100% accuracy .

- But this is expected as the pretrained models are efficient and have better performance then the simple CNN built from scratch.


