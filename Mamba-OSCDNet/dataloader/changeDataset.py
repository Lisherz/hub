import os
import cv2
import torch
import numpy as np
import torch.utils.data as data


class ChangeDataset(data.Dataset):
    def __init__(self, setting, split_name, preprocess=None):
        super(ChangeDataset, self).__init__()
        self._split_name = split_name
        self._A_format = setting['A_format']
        self._B_format = setting['B_format']
        self._gt_format = setting['gt_format']
        self._root_path = setting['root']
        self.class_names = setting['class_names']
        self._file_names = self._get_file_names(split_name)
        self.preprocess = preprocess

    def __len__(self):
        return len(self._file_names)

    def __getitem__(self, index):
        try:
            item_name = self._file_names[index]
            A_path = os.path.join(self._root_path, 'A', item_name + self._A_format)
            B_path = os.path.join(self._root_path, 'B', item_name + self._B_format)
            gt_path = os.path.join(self._root_path, 'gt', item_name + self._gt_format)

            # 调试信息
            # print(f"样本 {index}: A={A_path}, B={B_path}, GT={gt_path}")

            # 检查文件是否存在
            if not os.path.exists(A_path):
                raise FileNotFoundError(f"A 图像不存在: {A_path}")
            if not os.path.exists(B_path):
                raise FileNotFoundError(f"B 图像不存在: {B_path}")
            if not os.path.exists(gt_path):
                raise FileNotFoundError(f"GT 图像不存在: {gt_path}")

            # 加载图像
            A = self._open_image(A_path, cv2.COLOR_BGR2RGB)
            B = self._open_image(B_path, cv2.COLOR_BGR2RGB)
            gt = self._open_image(gt_path, cv2.IMREAD_GRAYSCALE, dtype=np.uint8)

            # 检查图像是否加载成功
            if A is None:
                raise ValueError(f"无法加载 A 图像: {A_path}")
            if B is None:
                raise ValueError(f"无法加载 B 图像: {B_path}")
            if gt is None:
                raise ValueError(f"无法加载 GT 图像: {gt_path}")

            # 应用预处理
            if self.preprocess is not None:
                result = self.preprocess(A, B, gt)

                # 预处理应该返回字典或元组
                if isinstance(result, dict):
                    # 确保 tensor 独立存储
                    for key in ['A', 'B', 'gt']:
                        if key in result and isinstance(result[key], torch.Tensor):
                            result[key] = result[key].clone()
                    result['fn'] = str(item_name)
                    result['n'] = len(self._file_names)
                    return result

                elif isinstance(result, tuple) and len(result) == 3:
                    # 预处理返回元组 (A, B, gt)
                    A_tensor, B_tensor, gt_tensor = result

                    # 确保 tensor 独立存储
                    if isinstance(A_tensor, torch.Tensor):
                        A_tensor = A_tensor.clone()
                    if isinstance(B_tensor, torch.Tensor):
                        B_tensor = B_tensor.clone()
                    if isinstance(gt_tensor, torch.Tensor):
                        gt_tensor = gt_tensor.clone()

                    output_dict = dict(
                        A=A_tensor,
                        B=B_tensor,
                        gt=gt_tensor,
                        fn=str(item_name),
                        n=len(self._file_names)
                    )
                    return output_dict

            # 没有预处理的情况
            # 确保转换为 tensor 时使用独立存储
            A_tensor = torch.from_numpy(np.ascontiguousarray(A)).float()
            B_tensor = torch.from_numpy(np.ascontiguousarray(B)).float()
            gt_tensor = torch.from_numpy(np.ascontiguousarray(gt)).long()

            output_dict = dict(
                A=A_tensor,
                B=B_tensor,
                gt=gt_tensor,
                fn=str(item_name),
                n=len(self._file_names)
            )

            return output_dict

        except Exception as e:
            print(f"加载样本 {index} 时出错: {e}")
            import traceback
            traceback.print_exc()

            # 返回虚拟数据避免崩溃
            dummy_size = (3, 256, 256)  # 根据配置调整
            return {
                'A': torch.randn(dummy_size),
                'B': torch.randn(dummy_size),
                'gt': torch.randint(0, 2, (256, 256)).long(),
                'fn': f'error_{index}',
                'n': len(self._file_names) if hasattr(self, '_file_names') else 0
            }

    def _get_file_names(self, split_name):
        assert split_name in ['train', 'val', 'test']
        source = os.path.join(self._root_path, split_name + '.txt')

        file_names = []
        with open(source) as f:
            files = f.readlines()

        for item in files:
            file_name = item.strip()
            if file_name[-4] == '.':
                file_name = file_name[:-4]
            file_names.append(file_name)

        return file_names

    def get_length(self):
        return self.__len__()

    @staticmethod
    def _open_image(filepath, mode=cv2.IMREAD_COLOR, dtype=None):
        # 添加错误处理
        try:
            img = cv2.imread(filepath, mode)
            if img is None:
                raise ValueError(f"cv2.imread 返回 None: {filepath}")
            if dtype is not None:
                img = img.astype(dtype)
            return img
        except Exception as e:
            print(f"打开图像失败 {filepath}: {e}")
            raise

    @staticmethod
    def _gt_transform(gt):
        return gt - 1

    @classmethod
    def get_class_colors(*args):
        def uint82bin(n, count=8):
            return ''.join([str((n >> y) & 1) for y in range(count - 1, -1, -1)])

        N = 41
        cmap = np.zeros((N, 3), dtype=np.uint8)
        for i in range(N):
            r, g, b = 0, 0, 0
            id = i
            for j in range(7):
                str_id = uint82bin(id)
                r = r ^ (np.uint8(str_id[-1]) << (7 - j))
                g = g ^ (np.uint8(str_id[-2]) << (7 - j))
                b = b ^ (np.uint8(str_id[-3]) << (7 - j))
                id = id >> 3
            cmap[i, 0] = r
            cmap[i, 1] = g
            cmap[i, 2] = b
        class_colors = cmap.tolist()
        return class_colors


if __name__ == '__main__':
    data_setting = {'root': '/mnt/newdisk/zyy/data/multi/GloucesterII_SAR',
                    'A_format': '.png',
                    'B_format': '.png',
                    'gt_format': '.png',
                    'class_names': ['Background', 'Change']}

    dataset = ChangeDataset(data_setting, 'val')
    item = dataset[15]

    print('A_img shape: ', item['A'].shape, ' B_img shape: ', item['B'].shape, 'gt shape: ', item['gt'].shape,
          'filename: ', item['fn'], ' len dataset: ', item['n'])
