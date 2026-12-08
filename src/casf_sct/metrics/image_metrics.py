import numpy as np
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

LOW,HIGH=-1024.,3071.
RANGE=HIGH-LOW

def evaluate(reference,prediction,roi,reference_support):
    ref=np.asarray(reference,dtype=np.float64);pred=np.asarray(prediction,dtype=np.float64)
    mask=np.asarray(roi);support=np.asarray(reference_support)
    if ref.ndim!=3 or ref.shape!=pred.shape or ref.shape!=mask.shape or ref.shape!=support.shape:
        raise ValueError('matching XYZ 3D arrays required')
    if not np.isin(mask,[0,1]).all() or not np.isin(support,[0,1]).all():
        raise ValueError('masks must be binary')
    mask=mask.astype(bool);support=support.astype(bool)
    if not mask.any() or np.any(mask&~support):raise ValueError('nonempty ROI must lie inside reference support')
    if not np.isfinite(ref[support]).all() or not np.isfinite(pred[support]).all():
        raise ValueError('nonfinite reference/prediction inside support')
    # Invalid values are outside all eligible windows; a finite fill avoids NaN propagation.
    raw_ref=np.where(support,ref,LOW);raw_pred=np.where(support,pred,LOW)
    r=np.clip(raw_ref,LOW,HIGH);p=np.clip(raw_pred,LOW,HIGH)
    def errors(a,b,m):
        if not m.any():return {'voxels':0,'MAE_HU':None,'RMSE_HU':None}
        d=a[m]-b[m]
        return {'voxels':int(m.sum()),'MAE_HU':float(np.mean(np.abs(d))),'RMSE_HU':float(np.sqrt(np.mean(d*d)))}
    clipped=errors(r,p,mask);raw=errors(raw_ref,raw_pred,mask);rmse=clipped['RMSE_HU']
    total=0.;count=0;slices=0
    if min(ref.shape[:2])>=11:
        for z in range(ref.shape[2]):
            centers=mask[:,:,z]&binary_erosion(support[:,:,z],structure=np.ones((11,11),bool),border_value=0)
            n=int(centers.sum())
            if not n:continue
            _,ssim=structural_similarity(r[:,:,z],p[:,:,z],data_range=RANGE,gaussian_weights=True,sigma=1.5,
                                         win_size=11,use_sample_covariance=False,K1=.01,K2=.03,full=True)
            total+=float(ssim[centers].sum());count+=n;slices+=1
    strata={}
    for name,cond in [('air',raw_ref<-200),('bone',raw_ref>=300),('other_tissue',(raw_ref>=-200)&(raw_ref<300))]:
        strata[name]=errors(raw_ref,raw_pred,mask&cond)
    return {'window_HU':[LOW,HIGH],'data_range_HU':RANGE,
            'windowed':clipped,'unclipped':raw,'nRMSE':rmse/RANGE,
            'PSNR_dB':float(20*np.log10(RANGE/rmse)) if rmse>0 else None,
            'PSNR_status':'finite' if rmse>0 else 'positive_infinity_exact_windowed_match',
            'SSIM':total/count if count else None,'SSIM_centers':count,'SSIM_slices':slices,
            'SSIM_center_fraction_of_ROI':count/int(mask.sum()),
            'reference_outside_window_fraction':float(np.mean((ref[mask]<LOW)|(ref[mask]>HIGH))),
            'prediction_outside_window_fraction':float(np.mean((pred[mask]<LOW)|(pred[mask]>HIGH))),
            'unclipped_tissue_errors':strata}

def structural_scores(sample, prediction):
    """HU-class Dice and reference-relative z differences, on the fixed ROI."""
    mask = sample['roi']
    ref = np.asarray(sample['reference'][mask], dtype=np.float64)
    pred = np.asarray(prediction[mask], dtype=np.float64)
    result = {}
    for name, reference, predicted in [('bone', ref >= 300, pred >= 300),
                                       ('air', ref < -200, pred < -200)]:
        count = int(reference.sum())
        denominator = int(reference.sum()+predicted.sum())
        result[name+'_Dice'] = float(2*np.count_nonzero(reference & predicted)/denominator) if count else None
        result[name+'_reference_voxels'] = count
        result[name+'_false_positive_fraction_of_roi'] = float(np.mean(predicted & ~reference))
    valid = mask[:, :, 1:] & mask[:, :, :-1]
    count = int(valid.sum())
    if count:
        ref = np.clip(np.asarray(sample['reference'], dtype=np.float64), LOW, HIGH)
        pred = np.clip(np.asarray(prediction, dtype=np.float64), LOW, HIGH)
        spacing = np.linalg.norm(sample['affine_RAS_mm'][:3, 2])
        difference = np.diff(pred, axis=2)-np.diff(ref, axis=2)
        result['Gz_MAE_HU_per_mm'] = float(np.mean(np.abs(difference[valid]))/spacing)
    else:
        result['Gz_MAE_HU_per_mm'] = None
    result['Gz_valid_edges'] = count
    return result
