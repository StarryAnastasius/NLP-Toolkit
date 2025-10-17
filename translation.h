#pragma once

#include <QtWidgets/QMainWindow>
#include "ui_translation.h"

class translation : public QMainWindow
{
    Q_OBJECT

public:
    translation(QWidget *parent = nullptr);
    ~translation();

private:
    Ui::translationClass ui;
};
