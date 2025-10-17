#include "translation.h"
#undef slots
#include <iostream>
#include <vector>
#include<torch/torch.h>
#include<torch/script.h>
#define slots Q_SLOTS


translation::translation(QWidget *parent)
    : QMainWindow(parent)
{
    ui.setupUi(this);
}

translation::~translation()
{}