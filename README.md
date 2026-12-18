# Essay Sheet Tools · 作文答题卡助手

本地处理双面扫描 PDF。按印刷布局识别首页和作文页，检测作文页姓名栏是否为空；若判为空白，将同组首页的手写姓名图像合成到作文页。主入口只导出作文页，另有双面检查工具。无需云端 OCR，不识别姓名文字。

## 使用

建议 Python 3.12，在虚拟环境中运行：

```sh
python -m pip install -r requirements.txt
python patch_answer_sheets.py --pdf input.pdf --inspect-only --output-dir output/check
python build_essay_only.py --pdf input.pdf --class-name sample --out-root output/essays
```

第一条处理命令只检查版式及配对，先核对报告和姓名对照图。第二条生成作文 PDF、审核拼图和页码映射，默认按 45,000,000 字节分卷。每次使用新的空输出目录。双面模式及其他参数见 `python patch_answer_sheets.py --help`。

## 适用范围

- `config.json` 是一种布局的样例，不是通用检测器。针对约 200 DPI、每页一张 JPEG、正反面都有姓名栏的扫描件。换模板需重新校准；没有姓名栏时不适用。
- 要求同一人的两页相邻，整份文件统一为正反或反正。版式和墨迹阈值无法证明身份；漏页、淡笔迹或错序可能导致误配。先小批测试，人工核对原件、页码及补贴结果。仅用于获授权的识别辅助副本，保留原件。
- 作文模式直接复制已有姓名的作文页；补名页默认以 JPEG 质量 95 重新编码。补名不代表正文已有作答。
- 原件、输出、日志和审核文件可能含个人信息，请放在仓库外，不要附在公开 Issue 中。

## 许可

本仓库原创代码采用 MIT License，不含第三方依赖。PyMuPDF 采用 AGPL 或商业授权，使用和分发组合程序时须另行遵守其许可，见 https://pymupdf.readthedocs.io/en/latest/about.html 。
