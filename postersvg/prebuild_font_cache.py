import json
import argparse
from pathlib import Path
from font_match import (
    get_all_fonts, 
    scan_font_inventory_parallel, 
    dedup_font_inventory, 
    group_fonts_by_family, 
    build_family_matcher
)

def main():
    ap = argparse.ArgumentParser()
    # 路径改成你的实际字体路径
    ap.add_argument("--font_cn_dir", type=str, default="/data1/fangsc/liuzq/font_cn")
    ap.add_argument("--font_com_dir", type=str, default="/data1/fangsc/liuzq/font_com")
    ap.add_argument("--font_gaoding_dir", type=str, default="/data1/fangsc/liuzq/gaoding")
    ap.add_argument("--out_cache", type=str, default="/data1/fangsc/liuzq/1/font_meta_cache.json")
    ap.add_argument("--workers", type=int, default=12, help="多进程的 CPU 核心数")
    args = ap.parse_args()

    font_cn_dir = Path(args.font_cn_dir)
    font_com_dir = Path(args.font_com_dir)
    font_gaoding_dir = Path(args.font_gaoding_dir)

    print("正在搜集所有字体文件路径...")
    all_fonts = []
    seen_font_paths = set()
    for font_dir in (font_cn_dir, font_com_dir, font_gaoding_dir):
        for font_path in get_all_fonts(font_dir):
            path_key = str(font_path)
            if path_key in seen_font_paths:
                continue
            seen_font_paths.add(path_key)
            all_fonts.append(font_path)

    print(f"共找到 {len(all_fonts)} 个字体文件，准备开启 {args.workers} 个进程进行解析...")
    
    # 1. 多进程扫描元数据
    raw_inventory = scan_font_inventory_parallel(all_fonts, max_workers=args.workers)
    
    # 2. 去重与构建匹配器
    print("正在去重并构建家族匹配引擎...")
    dedup_info = dedup_font_inventory(raw_inventory)
    font_families = group_fonts_by_family(dedup_info["fonts"])
    family_matcher = build_family_matcher(font_families)

    # 3. 保存 JSON 缓存
    print(f"解析完成！有效字体家族数量: {len(font_families)}")
    print(f"正在保存缓存至 {args.out_cache} ...")
    with open(args.out_cache, "w", encoding="utf-8") as f:
        json.dump({
            "font_families": font_families,
            "family_matcher": family_matcher
        }, f, ensure_ascii=False, indent=2)
    
    print("缓存构建成功！现在可以运行主清洗脚本了。")

if __name__ == "__main__":
    main()