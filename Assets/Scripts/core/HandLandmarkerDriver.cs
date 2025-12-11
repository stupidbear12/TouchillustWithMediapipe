using System;
using System.Linq;
using System.Reflection;
using UnityEngine;

/// <summary>
/// Samples 없이 HandLandmarker에 카메라 텍스처를 넣어주는 드라이버.
/// - handLandmarker: homuler의 HandLandmarker 컴포넌트(그 자체를 드래그)
/// - feed: 위 WebCamFeed
/// DetectAsync/Detect/Process... 같은 메서드를 "리플렉션"으로 찾아 호출합니다.
/// </summary>
public class HandLandmarkerDriver : MonoBehaviour
{
    public Component handLandmarker;    // HandLandmarker 컴포넌트 드래그
    public WebCamFeed feed;

    MethodInfo _detect1;    // Detect(Texture)
    MethodInfo _detect2;    // Detect(Texture, long timestampMicros)
    object[] _args1 = new object[1];
    object[] _args2 = new object[2];

    void Awake()
    {
        if (handLandmarker == null)
        {
            Debug.LogError("[HandLandmarkerDriver] handLandmarker is null.");
            enabled = false; return;
        }

        // 후보 메서드 이름들(버전별로 달라질 수 있음)
        var candidates = new[] { "DetectAsync", "Detect", "ProcessImage", "Invoke" };
        var t = handLandmarker.GetType();
        var methods = t.GetMethods(BindingFlags.Public | BindingFlags.Instance);

        // Texture 하나만 받는 오버로드
        _detect1 = methods.FirstOrDefault(m =>
        {
            if (!candidates.Contains(m.Name)) return false;
            var ps = m.GetParameters();
            return ps.Length == 1 && typeof(Texture).IsAssignableFrom(ps[0].ParameterType);
        });

        // Texture + timestamp(long) 받는 오버로드
        _detect2 = methods.FirstOrDefault(m =>
        {
            if (!candidates.Contains(m.Name)) return false;
            var ps = m.GetParameters();
            return ps.Length == 2 && typeof(Texture).IsAssignableFrom(ps[0].ParameterType)
                                  && (ps[1].ParameterType == typeof(long) || ps[1].ParameterType == typeof(System.Int64));
        });

        if (_detect1 == null && _detect2 == null)
        {
            Debug.LogError($"[HandLandmarkerDriver] Detect method not found on {t.FullName}. " +
                           "Check HandLandmarker API or import samples later.");
            enabled = false; return;
        }
        Debug.Log($"[HandLandmarkerDriver] Bound to {_detect1?.Name ?? _detect2?.Name}.");
    }

    void Update()
    {
        if (feed == null || feed.Texture == null || !feed.DidUpdateThisFrame) return;

        try
        {
            if (_detect2 != null)
            {
                _args2[0] = feed.Texture;
                // mediapipe는 마이크로초 타임스탬프를 자주 사용
                _args2[1] = (long)(Time.realtimeSinceStartupAsDouble * 1_000_000.0);
                _detect2.Invoke(handLandmarker, _args2);
            }
            else
            {
                _args1[0] = feed.Texture;
                _detect1.Invoke(handLandmarker, _args1);
            }
        }
        catch (Exception e)
        {
            Debug.LogException(e);
        }
    }
}
