import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';

interface LabChartProps {
  option: echarts.EChartsOption;
  height?: number | string;
  emptyMessage?: string;
  hasData?: boolean;
}

export const LabChart: React.FC<LabChartProps> = ({
  option,
  height = 240,
  emptyMessage = 'NO SIGNAL DATA ACQUIRED',
  hasData = true,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = echarts.init(containerRef.current, undefined, { renderer: 'canvas' });
    chartRef.current = chart;

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(containerRef.current);

    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!chartRef.current || !hasData) return;
    chartRef.current.setOption(option, { notMerge: true, lazyUpdate: true });
  }, [option, hasData]);

  return (
    <div className="recessed-well relative w-full" style={{ height }}>
      <div ref={containerRef} className="h-full w-full" />
      {!hasData && (
        <div className="font-mono-tech absolute inset-0 flex items-center justify-center text-xs text-[#909B8C]">
          {emptyMessage}
        </div>
      )}
    </div>
  );
};
