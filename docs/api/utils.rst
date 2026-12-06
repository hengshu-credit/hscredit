工具 ``hscredit.utils``
=======================

随机种子、pickle IO、数据描述、Pandas 扩展（``df.summary()`` / ``df.save()`` /
``df.show()``）、日志等通用工具。``import hscredit`` 时自动注册 Pandas 扩展方法。

.. rubric:: 展开不同版本的特征字典

``df.expand_features()`` 默认读取 ``features`` 列，自动收集所有记录中出现过的键。
各行缺失的键填为 ``NaN``，数值和数值字符串转为浮点数。
原字典列保留，同名特征列在原位置更新，新列按键首次出现的顺序追加。

.. code-block:: python

   import pandas as pd
   import hscredit

   credit_apply = pd.DataFrame({"features": [{"score": "610"}, {"score": 625, "limit": 3000}]})
   credit_apply = credit_apply.expand_features()
   # limit 列为 [NaN, 3000.0]。字典列名不同时可传入 column="特征"。

.. rubric:: DataFrame.show 的参数与用法

在 Notebook 中输入 ``table.show?``，或在 Python 中执行 ``help(table.show)``，
可以查看每个参数的默认值和传值示例。调用时用关键字指定参数。

.. code-block:: python

   import pandas as pd
   import hscredit

   table = pd.DataFrame({"样本总数": [80, 20], "坏样本率": [0.125, 0.25]})
   table.show(
       percent_cols=["坏样本率"],       # 按百分比显示
       precision={"坏样本率": 1},      # 0.125 显示为 12.5%
       condition_cols=["样本总数"],    # 数据条长度表示样本数
       color_cols=["坏样本率"],        # 背景色深浅表示坏样本率
   )

完整参数见 :meth:`hscredit.utils.BinTableDisplay.show`。

.. rubric:: 工具 API

.. automodule:: hscredit.utils
   :members:
   :imported-members:
   :show-inheritance:
