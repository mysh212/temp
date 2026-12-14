# AI HW2

## Project

This is ysh's homework project at class `人工智慧概論及實作` .

The goal of this project is to make the training process in Homework 2 easier.

The advantage using this project is listed below:

 - Automatic submission
 - Automatic ***learning rate*** adjustment
 - Automatic running tests / encoding
 - Adjustable environment variable
 - Interruptable training process
 - ... (plenty)

## Files

```
.
├── README.md
├── core
│   ├── general.py
│   ├── log.py
│   └── web.py
├── lib
│   ├── encode.py
│   ├── env.py
│   ├── model.py
│   ├── pre.py
│   ├── run.py
│   ├── submit.py
│   └── type.py
├── main.py
├── pyproject.toml
└── uv.lock
```

Above is the file structure of this project, as we can see, this project comes in standard ***Python*** format, using `uv` for environment magnagement.

## Usage

> In order to use this project, please follow the steps below to set up.

### Submodule

There's a submodule called `core` included in this project, remember to initialize it.

```bash
git submodule update --init
```

### Environment

The only environment file you have to set up by your self is `.env`, which should be placed in the root directory of this project.

And the format should look like this:

```
KAGGLE_API_TOKEN=<your-token>
```

We need this token from ***Kaggle*** just for submission purpose, if you don't really need this function, just left it blank.

And there's another environment file which we've already set up some hyper-parameters for you. It's located at `lib/env.py`, the reason I've put it in a ***Python*** file is that we can include and record the hyper-parameters into version control system just for laboratory tracking.

### File structures

And as a training bot, you should get it a Dataset obviously, so before you run any script in this project, just remember to download the dataset and put it into `data` directory.

And after you finished the doenloading process, the `data` directory should look like this:

```
data
├── test
│   ├── imgs
│   └── masks <- Not really
├── train
│   ├── imgs
│   └── masks
└── valid
    ├── imgs
    └── masks
```

And in order to make it easier to track the result after each modification or version, I personally suggest you to make a directory outside this project and use the ***symbolic link*** to link it into `data`.

### Dependencies

And as above, this project select `uv` as the environment manager, we can set the dependencies up easily using the following command:

```bash
python3 -m pip install uv
uv init
uv sync --no-dev
```

Note that if you need to use ***Jupyter Notebook*** for debugging purpose, just feel free to remove the `--no-dev` flag in the third line above.

### Run

And we all set up finally, just enter the command below:

```bash
uv run main.py
```

And if you're on a UNIX-based system, you can use a `screen` with the following command:

```bash
uv run main.py 2>&1 | tee -a data/t.out
```

Just for background job and make sure that you can attach to this session by typing:

```bash
tail -f data/t.out
```

## Results

After you finished training the very first ***EPOCH***, you should notice there are some new files generated `data`:

```
data
├── counts.json
├── losses.json
├── model.0.mdl
├── optr.st
├── pre.csv
├── sedr.st
├── t.out
├── test
│   ├── imgs
│   └── masks
├── train
│   ├── imgs
│   └── masks
└── valid
    ├── imgs
    └── masks
```

And below are the purpose of each file:

 - `counts.json` if you've turned on the flag `WEIGHT_BALANCE` then this file would appear, recording the total numbers of pixels among each classes.
 - `losses.json` recording ***loss*** value for each ***EPOCH*** and current ***learning rate***
 - `optr.st` the state dict of ***Optimizer***
 - `sedr.st` the state dict of ***Scheduler***

That's all, have fun.
