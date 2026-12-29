import { GoldCard } from "@/components/ui/gold";

const ChartCard = ({ title, height = "220px", children }) => (
  <GoldCard className="p-5">
    <div className="mb-4">
      <p className="text-[0.875rem] font-semibold text-[rgba(240,237,232,0.85)]">{title}</p>
    </div>
    <div style={{ height }}>{children}</div>
  </GoldCard>
);

export default ChartCard;
