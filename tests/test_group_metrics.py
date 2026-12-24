import unittest
import pandas as pd
from scripts.summarize_results import group_metrics

class GroupMetricsTest(unittest.TestCase):
    def test_stems_not_images_equally_weighted(self):
        # Three variants from one stem, one from another. Image mean would
        # misclassify the diseased group; the mean of stem means is positive.
        members=pd.DataFrame({"image_id":["a","b","c","d","e"],
                              "group_id":["g1","g1","g1","g1","g0"],
                              "label":[1,1,1,1,0],
                              "original_stem":["x","x","x","y","z"],
                              "selection":["retained"]*5})
        pred=members[["image_id","group_id","label"]].copy()
        pred["prob_disease"]=[.2,.2,.2,.9,.1]
        self.assertEqual(group_metrics(pred,members)["catas_group_macro_f1"],1.0)
        pred.loc[0,"label"]=0
        with self.assertRaisesRegex(ValueError,"labels/groups"):
            group_metrics(pred,members)
