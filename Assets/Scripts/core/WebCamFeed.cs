using UnityEngine;
using UnityEngine.UI;

public class WebCamFeed : MonoBehaviour
{
    [Header("Device")]
    public int deviceIndex = 0;
    public int width = 1280;
    public int height = 720;
    public int fps = 30;

    [Header("Preview (optional)")]
    public RawImage preview;           // UI 미리보기용 (없어도 됨)
    public bool mirrorHorizontally = true;

    WebCamTexture _tex;

    public Texture Texture => _tex;
    public bool DidUpdateThisFrame => _tex != null && _tex.didUpdateThisFrame;

    void OnEnable()
    {
        var devices = WebCamTexture.devices;
        if (devices == null || devices.Length == 0)
        {
            Debug.LogError("[WebCamFeed] No webcam devices found.");
            return;
        }
        deviceIndex = Mathf.Clamp(deviceIndex, 0, devices.Length - 1);
        _tex = new WebCamTexture(devices[deviceIndex].name, width, height, fps);
        _tex.Play();
        if (preview) preview.texture = _tex;
    }

    void Update()
    {
        if (preview && preview.rectTransform)    // 간단 미러링
        {
            var scale = preview.rectTransform.localScale;
            scale.x = mirrorHorizontally ? -Mathf.Abs(scale.x) : Mathf.Abs(scale.x);
            preview.rectTransform.localScale = scale;
        }
    }

    void OnDisable()
    {
        if (_tex != null)
        {
            if (_tex.isPlaying) _tex.Stop();
            Destroy(_tex);
            _tex = null;
        }
    }
}
