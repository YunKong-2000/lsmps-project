# Mac 与远程 GPU 服务器的工作流

代码通过 GitHub 更新。结果通过 Mac 发起的 SSH + rsync 单向下载，服务器无需连接 OpenAI。当前已在本机配置 `remote.local`，换机器时按 `remote.example` 创建该文件。使用已有 SSH 别名、登录凭据和已验证的主机密钥，脚本不会交互询问密码。

## 现在就可以用

在 Mac 的项目目录执行以下任一命令。

```bash
./scripts/sync_results.sh                    # 立即拉取一次
./scripts/watch_results.sh                   # 每轮结束后等 15 秒，Ctrl+C 退出
./scripts/sync_results.sh dam_break          # 仅拉指定算例
./scripts/sync_results.sh dam_break --fields # 额外拉取该算例下的 VTK 系列文件
```

- 服务器约定源目录为 `~/lsmps-results/`，本地对应 `results/`，保留相对路径。例如远程 `~/lsmps-results/dam_break/001/probe.csv` 会出现在本地 `results/dam_break/001/probe.csv`。使用手动运行方式时，程序需要将诊断文件写入这个远程结果目录。
- 默认跳过 neighbors.csv 和 rhs.csv，增加 `--ppe` 可取回这两类文件和 .mtx 矩阵。默认拉取小写扩展名 log、csv、tsv、json、jsonl、txt、out、err、yaml、yml。过滤依据是扩展名，大型 CSV 也会传输。`--fields` 增加 vtp、vtu、vtk、pvd、pvtu、pvtp。隐藏文件、符号链接及其他类型默认跳过。下载大量场文件前可把路径缩小到一个批次。
- 不执行删除，本地同名文件可能被远端新版本替换。分析笔记另存到其他目录。rsync 默认按大小和时间判断变化，日志建议追加写并定期 flush。写入中的 CSV 最后一行可能未完整。分析完整结果应等待任务结束后再同步一次。
- `watch_results.sh` 只在本地终端运行期间轮询。Mac 休眠或断开连接后可再次执行。无需把结果提交到 GitHub。`remote.local`、`results/`、`build/` 已加入 .gitignore。

## GitHub 交付与单步运行

远端 `~/lsmps-project/` 预留给 GitHub 仓库，结果放在同级目录，方便直接克隆。以下命令中的仓库地址换成实际地址。服务器需有对应仓库的读取权限。

```bash
# 在服务器上，仅空目录首次执行，已克隆的服务器跳过
git clone git@github.com:YunKong-2000/lsmps-project.git ~/lsmps-project

# 后续在 Mac 上更新远程检出
ssh amax 'cd ~/lsmps-project && git pull --ff-only'
```

提交并拉取本项目的 scripts 目录后即可测试后台启动和日志回传，不需要 GPU。在 Mac 执行：

```bash
./scripts/remote_run.sh smoke python3 -V
```

本服务器已完成克隆和构建。脚本检测到 CUDA 12.2 时构建至 `build/cuda122`，其他环境使用 `build`。先确认所选 GPU 可用。脚本不会自动选择占用较低的 GPU。

```bash
./scripts/remote_build.sh
./scripts/remote_run.sh hydrostatic env CUDA_VISIBLE_DEVICES=1 ./build/cuda122/lsmps --case hydrostatic --dp 0.03125 --steps 1 --dump-ppe
./scripts/remote_run.sh rotating_square env CUDA_VISIBLE_DEVICES=1 ./build/cuda122/lsmps --case rotating_square --dp 0.02 --steps 1 --dump-ppe
./scripts/sync_results.sh hydrostatic --fields --ppe
./scripts/remote_run.sh standing_wave env CUDA_VISIBLE_DEVICES=1 ./build/cuda122/lsmps --case standing_wave --dp .025 --dt-max .004 --end 13
./scripts/sync_results.sh standing_wave --fields
```

编译与运行命令均从远程仓库根目录启动。算例名是日志的分组名，后面是实际程序和参数。程序通过环境变量 `LSMPS_OUTPUT_DIR` 获取本次专属的绝对输出目录。若程序未读取它，脚本只能保证捕获标准输出和标准错误。每次任务新建 `算例名/UTC时间-进程号-随机数/`，编译任务放在 `_build/`。仓库版本写入 `commit.txt`，输出写入 `build.log` 或 `run.log`，结束标志为 `exitcode.txt`，0 表示正常退出。

远程任务用 nohup 启动，Mac 自动跟踪当前批次，取回任务退出码。Ctrl+C 停止本地跟踪，不发送远程终止命令。服务器重启、强制杀死进程或会话清理时可能没有退出标志，需按启动时显示的 PID 核对。重新跟踪可用 `./scripts/watch_results.sh 算例名/批次`，这个命令持续运行直到手动停止。

## 验证范围

- 实际 SSH 和 rsync 已用 `results/_check/environment.log` 验证首次拉取和追加更新。
- `python3 verification/remote_workflow.py` 用临时 Git 仓库、CMake 测试目标和本地模拟 SSH 验证编译与运行脚本、文件过滤和失败退出码。无需访问服务器，不编译 CUDA 程序。
- 已通过 GitHub SSH 拉取并完成 A100 构建、单步回归及真实结果回传，详见[开发进度](PROGRESS.md)。
